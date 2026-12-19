"""Does the verdict depend on how the face is framed? Sweeps crop padding.

Usage:
    python -m eval.diagnose_framing
    python -m eval.diagnose_framing --models ashish_vit dima806 prithiv_v2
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
PADDINGS = [0.0, 0.25, 0.5, 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="samples/models_test")
    ap.add_argument("--models", nargs="+", default=["ashish_vit", "dima806"])
    args = ap.parse_args()

    root = Path(args.root)
    files = [(g.name, f) for g in sorted(p for p in root.iterdir() if p.is_dir())
             for f in sorted(g.iterdir()) if f.suffix.lower() in EXTS]

    detectors = {p: FaceDetector(padding=p) for p in PADDINGS}
    views = {"full": []}
    for p in PADDINGS:
        views[f"pad{p}"] = []

    for group, f in files:
        rgb = np.array(Image.open(f).convert("RGB"))
        views["full"].append((group, rgb))
        for p, det in detectors.items():
            faces = det.detect(rgb)
            if faces:
                views[f"pad{p}"].append((group, faces[0].image))
    for det in detectors.values():
        det.close()

    rows = []
    for key in args.models:
        print(f"== {key}")
        clf = DeepfakeClassifier(CANDIDATES[key], fake_label=FAKE_LABEL_OVERRIDES.get(key))
        for view, items in views.items():
            probs = clf.predict([x[1] for x in items])
            for (group, _), p in zip(items, probs):
                rows.append({"model": key, "view": view, "group": group, "p_fake": float(p)})
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    df = pd.DataFrame(rows)
    table = df.pivot_table(index=["model", "view"], columns="group",
                           values="p_fake", aggfunc="mean").round(3)
    print("\nMean P(fake) per group (a good detector: low for real, high for fakes, in EVERY view)")
    print(table.to_string())

    out = Path("eval/results/framing_sweep.csv")
    df.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
