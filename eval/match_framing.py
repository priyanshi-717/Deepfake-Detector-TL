"""Does matching the training-data framing fix crop-based detection?

1. Measures face size in the in-domain images (face box height / image height).
2. Re-crops every image (square, reflect padding) so the face fills that same fraction.
3. Scores models on: full image, our default crop (padding 0.25), matched crop.

Usage:
    python -m eval.match_framing --indomain ~/datasets/deepfake-real/Dataset/Test
"""
import argparse
import gc
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from detector.face import FaceDetector
from detector.models import CANDIDATES, FAKE_LABEL_OVERRIDES, DeepfakeClassifier
from eval.sanity_indomain import collect

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_SIDE = 1024


def load_rgb(path) -> np.ndarray:
    rgb = np.array(Image.open(path).convert("RGB"))
    h, w = rgb.shape[:2]
    if max(h, w) > MAX_SIDE:
        s = MAX_SIDE / max(h, w)
        rgb = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return rgb


def matched_crop(rgb: np.ndarray, box, frac: float) -> np.ndarray:
    """Square crop centred on the face so box height / crop side == frac."""
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    side = int(round((y2 - y1) / frac))
    side = max(32, min(side, 2 * max(h, w)))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    pad = max(h, w)
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    sx, sy = cx + pad - side // 2, cy + pad - side // 2
    return padded[sy:sy + side, sx:sx + side].copy()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (model, dataset, view), g in df.groupby(["model", "dataset", "view"]):
        real = g[g["group"] == "real"]["p_fake"].values
        fakes = g[g["group"] != "real"]
        row = {"model": model, "dataset": dataset, "view": view, "n": len(g)}
        if len(real) and len(fakes):
            y = np.r_[np.zeros(len(real)), np.ones(len(fakes))]
            s = np.r_[real, fakes["p_fake"].values]
            row["acc@0.5"] = ((s >= 0.5) == y).mean()
            row["auc_all"] = roc_auc_score(y, s)
            for fg in sorted(fakes["group"].unique()):
                sub = fakes[fakes["group"] == fg]["p_fake"].values
                ys = np.r_[np.zeros(len(real)), np.ones(len(sub))]
                row[f"auc_{fg}"] = roc_auc_score(ys, np.r_[real, sub])
        out.append(row)
    return pd.DataFrame(out).round(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indomain", required=True)
    ap.add_argument("--own", default="samples/models_test")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["dima806", "ashish_vit", "prithiv_v2"])
    args = ap.parse_args()

    items = []  # (dataset, group, rgb)
    for label, f in collect(Path(args.indomain), args.n, args.seed):
        items.append(("kaggle", label, load_rgb(f)))
    own_root = Path(args.own)
    for g in sorted(p for p in own_root.iterdir() if p.is_dir()):
        for f in sorted(g.iterdir()):
            if f.suffix.lower() in EXTS:
                items.append(("own", g.name, load_rgb(f)))

    det0 = FaceDetector(padding=0.0, min_size=20)
    det25 = FaceDetector(padding=0.25)

    boxes = [None] * len(items)
    fracs = []
    for i, (ds, grp, rgb) in enumerate(items):
        faces = det0.detect(rgb)
        if faces:
            boxes[i] = faces[0].box
            if ds == "kaggle":
                fracs.append((faces[0].box[3] - faces[0].box[1]) / rgb.shape[0])
    det0.close()
    frac = float(np.median(fracs))
    print(f"Kaggle face height / image height: p10={np.percentile(fracs, 10):.2f} "
          f"median={frac:.2f} p90={np.percentile(fracs, 90):.2f}  -> using {frac:.2f}")

    views = {"full": [], "pad0.25": [], "matched": []}
    for (ds, grp, rgb), box in zip(items, boxes):
        views["full"].append((ds, grp, rgb))
        if box is None:
            continue
        c25 = det25.detect(rgb)
        if c25:
            views["pad0.25"].append((ds, grp, c25[0].image))
        views["matched"].append((ds, grp, matched_crop(rgb, box, frac)))
    det25.close()
    print({k: len(v) for k, v in views.items()}, "images per view")

    rows = []
    for key in args.models:
        print(f"== {key}")
        clf = DeepfakeClassifier(CANDIDATES[key], fake_label=FAKE_LABEL_OVERRIDES.get(key))
        for view, vitems in views.items():
            probs = clf.predict([x[2] for x in vitems])
            for (ds, grp, _), p in zip(vitems, probs):
                rows.append({"model": key, "dataset": ds, "view": view,
                             "group": grp, "p_fake": float(p)})
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    df = pd.DataFrame(rows)
    table = summarize(df)
    print("\n" + table.to_string(index=False))
    out = Path("eval/results/match_framing.csv")
    table.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
