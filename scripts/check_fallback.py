import src.envsetup  # noqa: F401  (must be first)
import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    a = ap.parse_args()
    lim = replace(MediaLimits(), margin=MODEL_MARGIN["effnet_b0_ffpp"])
    primary, fallback = MediaPipeFaceDetector(lim), YuNetFaceDetector(lim)
    used = Counter()
    for p, y in load_labeled(a.root):
        r = extract_with_fallback(p, primary, fallback, lim)
        det = r.meta.get("detector")
        used[(det, r.status.value)] += 1
        if "fallback" in det:
            print(f"  fallback: {'fake' if y else 'real'}  {r.status.value}  {p.name[:60]}")
    for k, v in sorted(used.items(), key=str):
        print(k, v)


if __name__ == "__main__":
    main()