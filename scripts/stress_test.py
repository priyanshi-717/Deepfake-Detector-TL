import src.envsetup  # noqa: F401  (must be first)
import argparse
import subprocess
from dataclasses import replace
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pandas as pd

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.envsetup import CACHE
from src.eval.degradations import CONDITIONS, H264
from src.eval.metrics import auc_ci, delta_auc_ci
from src.models.effnet import EfficientNetB0FFPP
from src.models.vit_hf import ViTDeepfake
from src.pipeline.aggregate import agg_median
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector


def reencode(src: Path, dst: Path, crf: int, height):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = ["-vf", rf"scale=-2:min({height}\,ih)"] if height else []      # downscale only, never upscale
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), *vf,
                    "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-an", str(dst)], check=True)


def score_all(items, models, base, primary, fallback) -> pd.DataFrame:
    rows, conds = [], [*CONDITIONS, *H264]
    for model in models:
        lim = replace(base, margin=MODEL_MARGIN.get(model.name, base.margin))
        for cond in conds:
            print(f"[{model.name}] {cond}", flush=True)
            for p, y in items:
                src, fn, status, score = p, CONDITIONS.get(cond), "ok", np.nan
                if cond in H264:
                    crf, h = H264[cond]
                    src = CACHE / "degraded" / cond / f"{p.stem}.mp4"
                    try:
                        reencode(p, src, crf, h)
                    except subprocess.CalledProcessError:
                        status = "encode_failed"
                if status == "ok":
                    r = extract_with_fallback(src, primary, fallback, lim, frame_fn=fn)
                    status = r.status.value
                    if status == "ok":
                        score = agg_median(model.predict_fake_prob(r.crops))
                rows.append(dict(model=model.name, condition=cond, clip=p.name, label=y, status=status, score=score))
    return pd.DataFrame(rows)


def report(df: pd.DataFrame):
    conds = list(dict.fromkeys(df["condition"]))
    for model, d in df.groupby("model"):
        ok = d[d["status"] == "ok"]
        n_ok = ok.groupby("clip")["condition"].nunique()
        keep = n_ok[n_ok == len(conds)].index
        print(f"\n{model}: {len(keep)} of {d['clip'].nunique()} clips usable under all {len(conds)} conditions")
        sub = ok[ok["clip"].isin(keep)]
        piv = sub.pivot(index="clip", columns="condition", values="score")
        ys = sub.groupby("clip")["label"].first().reindex(piv.index).to_numpy()
        ref = piv["clean"].to_numpy()
        print(f"{'condition':<17}{'lost':>5}{'AUC [95% CI]':>22}{'dAUC vs clean [95% CI]':>28}{'TPR@.5':>8}{'FPR@.5':>8}")
        for c in conds:
            s = piv[c].to_numpy()
            lost = int((d[d["condition"] == c]["status"] != "ok").sum())
            auc, lo, hi = auc_ci(ys, s)
            dl, dlo, dhi = delta_auc_ci(ys, ref, s)
            mark = "  <-- break" if dhi < 0 else ""
            print(f"{c:<17}{lost:>5}{f'{auc:.2f} [{lo:.2f}, {hi:.2f}]':>22}{f'{dl:+.2f} [{dlo:+.2f}, {dhi:+.2f}]':>28}"
                  f"{(s[ys == 1] >= 0.5).mean():>8.0%}{(s[ys == 0] >= 0.5).mean():>8.0%}{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--models", nargs="+", choices=["effnet", "vit"], default=["effnet"])
    ap.add_argument("--cache", type=Path, default=Path("results/stress_scores.csv"))
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()

    if a.cache.exists() and not a.rescore:
        df = pd.read_csv(a.cache)
    else:
        base = MediaLimits()
        models = [EfficientNetB0FFPP() if m == "effnet" else ViTDeepfake() for m in a.models]
        df = score_all(load_labeled(a.root), models, base, MediaPipeFaceDetector(base), YuNetFaceDetector(base))
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.cache, index=False)
    report(df)


if __name__ == "__main__":
    main()
