import src.envsetup  # noqa: F401  (must be first)
import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from src.config import IMAGE_EXT, VIDEO_EXT, MediaLimits
from src.pipeline.extract import extract_media
from src.pipeline.faces import MediaPipeFaceDetector
from src.pipeline.profiling import peak_memory_mb

STAGES = ["decode", "resize", "detect", "crop", "infer"]


def collect(paths):
    out = []
    for p in map(Path, paths):
        out += sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXT | VIDEO_EXT) if p.is_dir() else [p]
    return out


def run_proxy(torch, model, crops, timer):
    x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float().div_(255)
    with torch.inference_mode(), timer.stage("infer"):
        model(x)


def per_frame(res, stage):
    n = len(res.crops) if stage == "infer" else len(res.frames)
    return res.timer.total(stage) / n if n and res.timer.samples.get(stage) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="files and/or folders")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--proxy-infer", action="store_true", help="time a random-weight EfficientNet-B0 on CPU")
    ap.add_argument("--save-crops", type=Path, help="write PNG crops here for visual checks")
    a = ap.parse_args()

    lim = replace(MediaLimits(), num_frames=a.frames)
    files = collect(a.paths)
    det = MediaPipeFaceDetector(lim)

    proxy = None
    if a.proxy_infer:
        import torch, torchvision
        torch.manual_seed(0)
        model = torchvision.models.efficientnet_b0(weights=None, num_classes=2).eval()
        with torch.inference_mode():
            model(torch.zeros(4, 3, 224, 224))               # warm-up
        proxy = (torch, model)
        print(f"[proxy] torch {torch.__version__}, CPU threads={torch.get_num_threads()}")

    extract_media(files[0], det, lim)                         # warm-up (codec/detector init), discarded

    hdr = (f"{'file':<26}{'status':<12}{'frm':>4}{'face%':>7}{'multi%':>8}{'trk':>5}"
           + "".join(f"{s:>9}" for s in STAGES) + f"{'total':>9}   (ms/frame)")
    print("\n" + hdr + "\n" + "-" * len(hdr))

    agg, agg_frames, notes = defaultdict(float), 0, []
    for f in files:
        r = extract_media(f, det, lim)
        if proxy and r.crops:
            run_proxy(*proxy, r.crops, r.timer)
        vals = {s: per_frame(r, s) for s in STAGES}
        total = sum(v for v in vals.values() if v)
        n, nf = len(r.frames), len(r.crops)
        print(f"{f.name[:25]:<26}{r.status.value:<12}{n:>4}{r.face_rate:>7.0%}{r.multi_face_ratio:>8.0%}{len(r.tracks):>5}"
              + "".join(f"{v:>9.1f}" if v is not None else f"{'-':>9}" for v in vals.values())
              + f"{total:>9.1f}")
        if r.message:
            notes.append(f"  {f.name}: {r.status.value} - {r.message}")
        notes += [f"  {f.name}: {w}" for w in r.warnings]
        if r.status.value == "ok":
            agg_frames += n
            for s in STAGES:
                agg[s] += r.timer.total(s)
        if a.save_crops and r.crops:
            a.save_crops.mkdir(parents=True, exist_ok=True)
            for fr in r.frames:
                if fr.crop is not None:
                    ok, buf = cv2.imencode(".png", cv2.cvtColor(fr.crop, cv2.COLOR_RGB2BGR))
                    buf.tofile(str(a.save_crops / f"{f.stem}_f{fr.index:05d}.png"))

    if notes:
        print("\nNotes:\n" + "\n".join(notes))
    tot = sum(agg.values())
    if tot:
        print("\nShare of pipeline time (successful files):")
        for s in STAGES:
            if agg[s]:
                print(f"  {s:<8}{agg[s] / agg_frames:>8.1f} ms/frame   {agg[s] / tot:>6.1%}")
    print(f"\nPeak memory: {peak_memory_mb():.0f} MB")


if __name__ == "__main__":
    main()