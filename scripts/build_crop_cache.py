import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.envsetup import CACHE
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--out", type=Path, default=CACHE / "bench" / "crops_effnet.npz")
    a = ap.parse_args()

    lim = replace(MediaLimits(), margin=MODEL_MARGIN["effnet_b0_ffpp"])
    primary, fallback = MediaPipeFaceDetector(lim), YuNetFaceDetector(lim)
    crops, clip_id, labels, names = [], [], [], []
    for p, y in load_labeled(a.root):
        r = extract_with_fallback(p, primary, fallback, lim)
        if r.status.value != "ok":
            print(f"skipped {p.name}: {r.status.value}")
            continue
        cid = len(names)
        names.append(p.name)
        labels.append(y)
        for c in r.crops:
            crops.append(c)
            clip_id.append(cid)

    is_calib = np.array([i % 4 == 0 for i in range(len(names))])        # deterministic, balanced split
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, crops=np.stack(crops), clip_id=np.array(clip_id), labels=np.array(labels),
             names=np.array(names), is_calib=is_calib)
    print(f"{len(names)} clips, {len(crops)} crops -> {a.out}")
    print(f"calibration clips: {int(is_calib.sum())}, evaluation clips: {int((~is_calib).sum())}")


if __name__ == "__main__":
    main()
