"""Compare candidate HuggingFace deepfake classifiers on your own test images.

Folders (the folder name is the group; only 'real' counts as real):
    samples/models_test/real/
    samples/models_test/gan_fake/
    samples/models_test/diffusion_fake/

Usage:
    python -m eval.compare_models
    python -m eval.compare_models --no-crop
    python -m eval.compare_models --models prithiv_v2 dima806
"""
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from detector.face import FaceDetector
from detector.models import CANDIDATES, FAKE_LABEL_OVERRIDES, DeepfakeClassifier

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def load_inputs(root: Path, crop: bool):
    det = FaceDetector() if crop else None
    items, skipped = [], 0
    for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(group_dir.iterdir()):
            if f.suffix.lower() not in EXTS:
                continue
            rgb = np.array(Image.open(f).convert("RGB"))
            if crop:
                faces = det.detect(rgb)
                if not faces:
                    skipped += 1
                    print(f"  no face found, skipped: {f}")
                    continue
                rgb = faces[0].image
            items.append((group_dir.name, f.name, rgb))
    if det:
        det.close()
    return items, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="samples/models_test")
    ap.add_argument("--models", nargs="+", default=list(CANDIDATES))
    ap.add_argument("--no-crop", action="store_true", help="classify the full image")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    crop = not args.no_crop
    items, skipped = load_inputs(Path(args.root), crop)
    if not items:
        raise SystemExit("No images found. Fill the folders under " + args.root)
    print(f"{len(items)} images ({'face crops' if crop else 'full images'}), {skipped} skipped")

    rows = []
    for key in args.models:
        print(f"\n== {key}: {CANDIDATES[key]}")
        try:
            clf = DeepfakeClassifier(CANDIDATES[key], fake_label=FAKE_LABEL_OVERRIDES.get(key))
            print("   labels:", clf.id2label, "-> fake index:", clf.fake_index)
            probs = clf.predict([x[2] for x in items])
        except Exception as e:
            print(f"   FAILED, skipping {key}: {e}")
            continue
        for (group, name, _), p in zip(items, probs):
            rows.append({"model": key, "group": group, "file": name, "p_fake": float(p)})
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    if not rows:
        raise SystemExit("No model produced results.")

    df = pd.DataFrame(rows)
    df["pred_fake"] = df["p_fake"] >= args.threshold
    df["correct"] = df["pred_fake"] == (df["group"] != "real")

    summary = df.groupby(["model", "group"]).agg(
        n=("p_fake", "size"),
        mean_p_fake=("p_fake", "mean"),
        accuracy=("correct", "mean"),
    ).round(3)
    print("\nPer group:\n" + summary.to_string())

    real = df[df["group"] == "real"].groupby("model")["correct"].mean().rename("real_acc")
    fake = df[df["group"] != "real"].groupby("model")["correct"].mean().rename("fake_acc")
    overall = pd.concat([real, fake], axis=1)
    overall["balanced"] = overall.mean(axis=1)
    print("\nReal vs fake (all fake groups pooled):\n" + overall.round(3).to_string())

    out = Path("eval/results") / f"shortlist_{'crop' if crop else 'full'}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
