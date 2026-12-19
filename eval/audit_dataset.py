"""Quick audit of an image dataset: class counts, simple stats, single-feature shortcut AUCs.

Labels come from folder names (nearest folder first). Check the printed counts to make sure
they look right.

Usage:
    python -m eval.audit_dataset --root ~/datasets/celebdf
"""
import argparse
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import pandas as pd
from sklearn.metrics import roc_auc_score

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
FAKE = {"fake", "ai", "generated", "synthetic", "sd", "deepfake", "artificial", "manipulated"}
REAL = {"real", "human", "original", "authentic", "genuine"}
SPLITS = {"train", "training", "val", "valid", "validation", "test", "testing"}


def tokens(part: str):
    return set(t for t in re.split(r"[^a-z0-9]+", part.lower()) if t)


def label_of(parts):
    for p in reversed(parts[:-1]):
        t = tokens(p)
        is_fake, is_real = bool(t & FAKE), bool(t & REAL)
        if is_fake and not is_real:
            return "fake"
        if is_real and not is_fake:
            return "real"
    return None


def split_of(parts):
    for p in parts[:-1]:
        if p.lower() in SPLITS:
            return p.lower()
    return "all"


def features(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    h, w = img.shape
    return {
        "file_kb": path.stat().st_size / 1024,
        "width": w,
        "height": h,
        "mean_gray": float(img.mean()),
        "sharpness": float(cv2.Laplacian(img, cv2.CV_64F).var()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n", type=int, default=600, help="images sampled per class for the stats")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    files = []
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() in EXTS:
            parts = f.relative_to(root).parts
            files.append((split_of(parts), label_of(parts), f))
    if not files:
        raise SystemExit(f"No images found under {root}")

    counts = Counter((s, l) for s, l, _ in files)
    print("Images per split / class:")
    for (s, l), c in sorted(counts.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        print(f"  {s:12s} {str(l):8s} {c:7d}")

    # Distinct source videos, when filenames follow ..._frame<N>_...
    vids = defaultdict(Counter)
    for s, l, f in files:
        if "_frame" in f.name and l:
            vids[l][f.name.split("_frame")[0]] += 1
    for l, c in vids.items():
        print(f"Videos in '{l}': {len(c)} distinct, up to {max(c.values())} frames per video")

    rng = random.Random(args.seed)
    rows = []
    for label in ("real", "fake"):
        pool = [f for _, l, f in files if l == label]
        for f in rng.sample(pool, min(args.n, len(pool))):
            feat = features(f)
            if feat:
                rows.append({"label": label, **feat})
    df = pd.DataFrame(rows)
    if df["label"].nunique() < 2:
        raise SystemExit("Could not find both a real and a fake class from the folder names.")

    y = (df["label"] == "fake").astype(int)
    out = []
    for feat in ["file_kb", "width", "height", "mean_gray", "sharpness"]:
        out.append({
            "feature": feat,
            "median_real": round(df.loc[df.label == "real", feat].median(), 2),
            "median_fake": round(df.loc[df.label == "fake", feat].median(), 2),
            "shortcut_auc": round(roc_auc_score(y, df[feat]), 3),
        })
    print("\nSingle-feature shortcut check (AUC far from 0.5, above 0.7 or below 0.3, = trivial shortcut):")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main()
