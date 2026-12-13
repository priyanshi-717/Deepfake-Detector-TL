import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.sanity_check_models import load_labeled, method_of
from src.config import MODEL_MARGIN, MediaLimits
from src.eval.metrics import auc_ci
from src.models.effnet import EfficientNetB0FFPP
from src.models.vit_hf import ViTDeepfake
from src.pipeline.aggregate import AGGREGATORS
from src.pipeline.extract import extract_media
from src.pipeline.faces import MediaPipeFaceDetector


def score_frames(items, models, base, det) -> pd.DataFrame:
    rows = []
    for model in models:
        lim = replace(base, margin=MODEL_MARGIN.get(model.name, base.margin))
        for p, y in items:
            r = extract_media(p, det, lim)
            if r.status.value != "ok":
                continue
            fr = [f for f in r.frames if f.crop is not None]
            scores = model.predict_fake_prob([f.crop for f in fr])
            rows += [dict(model=model.name, clip=p.name, label=y, method=method_of(p, y),
                          frame_idx=f.index, t_s=f.t_s, p_fake=float(s)) for f, s in zip(fr, scores)]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--cache", type=Path, default=Path("results/frame_scores.csv"))
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()

    if a.cache.exists() and not a.rescore:
        df = pd.read_csv(a.cache)
    else:
        base = MediaLimits()
        df = score_frames(load_labeled(a.root), [EfficientNetB0FFPP(), ViTDeepfake()], base,
                          MediaPipeFaceDetector(base))
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.cache, index=False)

    per_clip = df.groupby(["model", "clip"]).size()
    print(f"{df['clip'].nunique()} clips; median {per_clip.median():.0f} scored frames/clip "
          f"(min {per_clip.min()}, max {per_clip.max()})\n")
    print(f"{'model':<18}{'aggregator':<15}{'AUC':>6}{'95% CI':>16}")
    for model, d in df.groupby("model"):
        d = d.sort_values(["clip", "frame_idx"])
        labels = d.groupby("clip")["label"].first()
        print(f"{model:<18}{'(per-frame)':<15}{roc_auc_score(d.label, d.p_fake):>6.2f}{'n/a':>16}")
        for name, fn in AGGREGATORS.items():
            s = d.groupby("clip")["p_fake"].apply(lambda x: fn(x.to_numpy())).reindex(labels.index)
            auc, lo, hi = auc_ci(labels.to_numpy(), s.to_numpy())
            print(f"{model:<18}{name:<15}{auc:>6.2f}{f'[{lo:.2f}, {hi:.2f}]':>16}")


if __name__ == "__main__":
    main()