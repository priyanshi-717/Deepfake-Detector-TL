"""Baseline: pre-trained detectors on Celeb-DF (cross-dataset, zero-shot).

Samples balanced real/fake videos and a few frames per video, then scores each model on the
full 128px image and on our matched face crop. Reports image-level and video-level AUC.

Usage:
    python -m eval.celebdf_baseline --root "~/datasets/celebdf/Celeb-DF Preprocessed"
"""
import argparse
import gc
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from detector.face import FaceDetector, matched_crop
from detector.models import CANDIDATES, FAKE_LABEL_OVERRIDES, DeepfakeClassifier

EXTS = {".jpg", ".jpeg", ".png"}


def collect(root: Path, n_videos: int, frames_per_video: int, seed: int):
    groups = {"real": defaultdict(list), "fake": defaultdict(list)}
    for f in sorted(root.rglob("*")):
        if f.suffix.lower() not in EXTS or "_frame" not in f.name:
            continue
        label = f.parent.name.lower()
        if label in groups:
            groups[label][f.name.split("_frame")[0]].append(f)
    rng = random.Random(seed)
    items = []
    for label, vids in groups.items():
        keys = sorted(vids)
        for v in rng.sample(keys, min(n_videos, len(keys))):
            files = vids[v]
            for f in rng.sample(files, min(frames_per_video, len(files))):
                items.append((label, v, f))
    return items


def metrics(rows):
    df = pd.DataFrame(rows)
    y = (df["label"] == "fake").astype(int).values
    p = df["p_fake"].values
    pred = p >= 0.5
    vid = df.groupby(["label", "video"])["p_fake"].mean().reset_index()
    yv = (vid["label"] == "fake").astype(int).values
    return {
        "n_images": len(df),
        "auc": roc_auc_score(y, p),
        "bal_acc@0.5": (pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2,
        "n_videos": len(vid),
        "video_auc": roc_auc_score(yv, vid["p_fake"].values),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--n-videos", type=int, default=300, help="videos per class")
    ap.add_argument("--frames", type=int, default=2, help="frames per video")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--models", nargs="+", default=["dima806", "ashish_vit", "prithiv_v2"])
    args = ap.parse_args()

    items = collect(Path(args.root).expanduser(), args.n_videos, args.frames, args.seed)
    imgs = [(l, v, np.array(Image.open(f).convert("RGB"))) for l, v, f in items]
    print(f"{len(imgs)} images from {len({(l, v) for l, v, _ in imgs})} videos")

    det = FaceDetector(padding=0.0, min_size=20)
    views = {"full": [], "matched": []}
    found = {"real": [0, 0], "fake": [0, 0]}
    frac = {"real": [], "fake": []}
    for label, vid, rgb in imgs:
        views["full"].append((label, vid, rgb))
        found[label][1] += 1
        faces = det.detect(rgb)
        if faces:
            found[label][0] += 1
            box = faces[0].box
            frac[label].append((box[3] - box[1]) / rgb.shape[0])
            views["matched"].append((label, vid, matched_crop(rgb, box)))
    det.close()
    for label in ("real", "fake"):
        d, t = found[label]
        print(f"{label}: face found in {d}/{t}; median face height / image height = "
              f"{np.median(frac[label]):.2f}")

    results = []
    for key in args.models:
        print(f"== {key}")
        clf = DeepfakeClassifier(CANDIDATES[key], fake_label=FAKE_LABEL_OVERRIDES.get(key))
        for view, vitems in views.items():
            probs = clf.predict([x[2] for x in vitems])
            rows = [{"label": l, "video": v, "p_fake": float(p)}
                    for (l, v, _), p in zip(vitems, probs)]
            results.append({"model": key, "view": view, **metrics(rows)})
        del clf
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    table = pd.DataFrame(results).round(3)
    print("\n" + table.to_string(index=False))
    out = Path("eval/results/celebdf_baseline.csv")
    table.to_csv(out, index=False)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
