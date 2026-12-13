import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.eval.metrics import auc_ci
from src.models.effnet import EfficientNetB0FFPP
from src.models.vit_hf import ViTDeepfake
from src.pipeline.aggregate import agg_median
from src.pipeline.extract import extract_with_fallback
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector


def score_set(root, tag, models, base, primary, fallback) -> list:
    rows, items = [], load_labeled(root)
    for model in models:
        lim = replace(base, margin=MODEL_MARGIN.get(model.name, base.margin))
        for i, (p, y) in enumerate(items):
            r = extract_with_fallback(p, primary, fallback, lim)
            ok = r.status.value == "ok"
            rows.append(dict(set=tag, model=model.name, clip=p.name, label=y, status=r.status.value,
                             score=agg_median(model.predict_fake_prob(r.crops)) if ok else np.nan,
                             detector=r.meta.get("detector", "")))
            if (i + 1) % 25 == 0:
                print(f"  [{model.name}] {tag}: {i + 1}/{len(items)}", flush=True)
    return rows


def rates(s, y, thr):
    return (s[y == 1] >= thr).mean(), (s[y == 0] >= thr).mean()


def report(df: pd.DataFrame):
    for model, d in df.groupby("model"):
        dev = d[(d["set"] == "ffpp_dev") & (d["status"] == "ok")]
        dev_thr = float(np.percentile(dev[dev["label"] == 0]["score"], 95))    # dev_threshold: 5% FPR on FF++ real clips
        dev_auc = auc_ci(dev["label"].to_numpy(), dev["score"].to_numpy())
        cd = d[d["set"] == "celebdf"]
        ok = cd[cd["status"] == "ok"]
        y, s = ok["label"].to_numpy(), ok["score"].to_numpy()
        auc, lo, hi = auc_ci(y, s)
        print(f"\n=== {model} ===")
        print(f"FF++ dev AUC {dev_auc[0]:.2f} [{dev_auc[1]:.2f}, {dev_auc[2]:.2f}]; threshold from FF++ dev (5% FPR) = {dev_thr:.3f}")
        print(f"Celeb-DF clips: {len(cd)} total, {len(ok)} usable, "
              f"{int(((cd['status'] != 'ok') & (cd['label'] == 1)).sum())} fake and "
              f"{int(((cd['status'] != 'ok') & (cd['label'] == 0)).sum())} real lost; "
              f"fallback used on {int(ok['detector'].str.contains('fallback').sum())}")
        print(f"Celeb-DF zero-shot AUC {auc:.2f} [{lo:.2f}, {hi:.2f}]")
        for name, thr in (("0.5", 0.5), ("FF++-dev thr", dev_thr)):
            tpr, fpr = rates(s, y, thr)
            print(f"  @{name:<13} TPR {tpr:.0%}  FPR {fpr:.0%}")
        ok = ok.assign(source=ok["clip"].str.split("__").str[0])
        print(f"  {'source':<18}{'n':>4}{'mean score':>12}{'>=0.5':>8}{'>=dev thr':>11}")
        for src, g in ok.groupby("source"):
            print(f"  {src:<18}{len(g):>4}{g['score'].mean():>12.3f}{(g['score'] >= 0.5).mean():>8.0%}{(g['score'] >= dev_thr).mean():>11.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--celebdf", type=Path, default=Path("samples/celebdf"))
    ap.add_argument("--cache", type=Path, default=Path("results/zero_shot_scores.csv"))
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()

    if a.cache.exists() and not a.rescore:
        df = pd.read_csv(a.cache)
    else:
        base = MediaLimits()
        primary, fallback = MediaPipeFaceDetector(base), YuNetFaceDetector(base)
        models = [EfficientNetB0FFPP(), ViTDeepfake()]
        rows = score_set(a.dev, "ffpp_dev", models, base, primary, fallback)
        rows += score_set(a.celebdf, "celebdf", models, base, primary, fallback)
        df = pd.DataFrame(rows)
        a.cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.cache, index=False)
    report(df)


if __name__ == "__main__":
    main()
