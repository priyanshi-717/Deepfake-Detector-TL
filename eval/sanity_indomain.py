"""In-domain sanity check on the Kaggle dataset the dima806 model was trained on.

Samples N real + N fake images (label = parent folder name containing 'real'/'fake'),
then scores each model on the full image and on our MediaPipe crop (padding 0.25).

Usage:
    python -m eval.sanity_indomain --root ~/datasets/deepfake-real/Dataset/Test --n 100
"""
import argparse
import gc
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from detector.face import FaceDetector
from detector.models import CANDIDATES, FAKE_LABEL_OVERRIDES, DeepfakeClassifier

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def collect(root: Path, n: int, seed: int):
    by = {"real": [], "fake": []}
    for f in sorted(root.expanduser().rglob("*")):
        if f.suffix.lower() not in EXTS:
            continue
        parent = f.parent.name.lower()
        if "real" in parent:
            by["real"].append(f)
        elif "fake" in parent:
            by["fake"].append(f)
    if not by["real"] or not by["fake"]:
        raise SystemExit(f"Could not find real/fake folders under {root}. Found: "
                         f"{len(by['real'])} real, {len(by['fake'])} fake")
    rng = random.Random(seed)
    return [(label, f) for label, files in by.items()
            for f in rng.sample(files, min(n, len(files)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["dima806", "ashish_vit", "prithiv_v2"])
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    files = collect(Path(args.root), args.n, args.seed)
    imgs = [(label, np.array(Image.open(f).convert("RGB"))) for label, f in files]
    sizes = pd.Series([im.shape[0] for _, im in imgs])
    print(f"{len(imgs)} images, image height min/median/max: "
          f"{sizes.min()}/{int(sizes.median())}/{sizes.max()}")

    det = FaceDetector(padding=0.25)
    crops = []
    for label, rgb in imgs:
        faces = det.detect(rgb)
        if faces:
            crops.append((label, faces[0].image))
    det.close()
    print(f"face found in {len(crops)}/{len(imgs)} images")
    if crops:
        ch = pd.Series([c.shape[0] for _, c in crops])
        print(f"crop height min/median/max: {ch.min()}/{int(ch.median())}/{ch.max()}")

    views = {"full": imgs, "crop0.25": crops}
    rows = []
    for key in args.models:
        print(f"\n== {key}")
        clf = DeepfakeClassifier(CANDIDATES[key], fake_label=FAKE_LABEL_OVERRIDES.get(key))
        for view, items in views.items():
            if not items:
                continue
            probs = clf.predict([x[1] for x in items])
            y = np.array([1 if lab == "fake" else 0 for lab, _ in items])
            rows.append({
                "model": key, "view": view, "n": len(items),
                "acc@thr": float(((probs >= args.threshold) == y).mean()),
                "auc": float(roc_auc_score(y, probs)) if len(set(y)) > 1 else float("nan"),
                "mean_p_real": float(probs[y == 0].mean()),
                "mean_p_fake": float(probs[y == 1].mean()),
            })
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    df = pd.DataFrame(rows).round(3)
    print("\n" + df.to_string(index=False))
    out = Path("eval/results/indomain.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
