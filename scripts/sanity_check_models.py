import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from src.config import IMAGE_EXT, VIDEO_EXT, MediaLimits
from src.models.effnet import EfficientNetB0FFPP
from src.models.vit_hf import ViTDeepfake
from src.pipeline.extract import extract_media
from src.pipeline.faces import MediaPipeFaceDetector


def load_labeled(root: Path):
    items = []
    for label, sub in ((0, "real"), (1, "fake")):
        items += [(p, label) for p in sorted((root / sub).rglob("*")) if p.suffix.lower() in VIDEO_EXT | IMAGE_EXT]
    return items


def method_of(path: Path, label: int) -> str:
    if label == 0:
        return "real"
    low = path.name.lower()
    for m in ("deepfakedetection", "deepfakes", "face2face", "faceshifter", "faceswap", "neuraltextures"):
        if m in low:
            return m
    return "fake_other"


def auc_ci(ys, scores, n_boot=1000, seed=0):
    ys, scores = np.asarray(ys), np.asarray(scores)
    if len(set(ys)) < 2:
        return np.nan, np.nan, np.nan
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(ys), len(ys))
        if len(set(ys[i])) == 2:
            aucs.append(roc_auc_score(ys[i], scores[i]))
    return roc_auc_score(ys, scores), *np.percentile(aucs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    ap.add_argument("--margins", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20, 0.25])
    ap.add_argument("--detail-margin", type=float, default=0.15)
    a = ap.parse_args()

    items = load_labeled(a.root)
    base = MediaLimits()
    det = MediaPipeFaceDetector(base)
    models = [EfficientNetB0FFPP(fake_idx=0),
              EfficientNetB0FFPP(fake_idx=1), ViTDeepfake()]

    rows, detail = [], {}
    for mg in a.margins:
        lim = replace(base, margin=mg)
        results = [(p, y, extract_media(p, det, lim)) for p, y in items]
        ok = [(p, y, r) for p, y, r in results if r.status.value == "ok"]
        if mg == a.margins[0]:
            for p, y, r in results:
                if r.status.value != "ok":
                    print(f"  skipped {p.name}: {r.status.value} - {r.message}")
            print(f"  {len(ok)} usable clips ({sum(y == 0 for _, y, _ in ok)} real, {sum(y == 1 for _, y, _ in ok)} fake)")
        ys = np.array([y for _, y, _ in ok])
        for model in models:
            scores = np.array([model.predict_fake_prob(r.crops).mean() for _, _, r in ok])
            auc, lo, hi = auc_ci(ys, scores)
            rows.append((model.name, mg, scores[ys == 0].mean(), scores[ys == 1].mean(), auc, lo, hi))
            detail[(model.name, mg)] = [(method_of(p, y), p.name, y, s) for (p, y, _), s in zip(ok, scores)]

    print(f"\n{'model':<22}{'margin':>7}{'P|real':>8}{'P|fake':>8}{'AUC':>7}{'95% CI':>16}")
    for n, mg, mr, mf, auc, lo, hi in rows:
        print(f"{n:<22}{mg:>7.2f}{mr:>8.3f}{mf:>8.3f}{auc:>7.2f}{f'[{lo:.2f}, {hi:.2f}]':>16}")

    print(f"\nMean P(fake) by manipulation method at margin {a.detail_margin}:")
    names = [m.name for m in models]
    methods = sorted({d[0] for d in detail[(names[0], a.detail_margin)]}, key=lambda m: (m != "real", m))
    print(f"{'method':<20}{'n':>4}" + "".join(f"{n:>22}" for n in names))
    for m in methods:
        sel = [i for i, d in enumerate(detail[(names[0], a.detail_margin)]) if d[0] == m]
        print(f"{m:<20}{len(sel):>4}" + "".join(
            f"{np.mean([detail[(n, a.detail_margin)][i][3] for i in sel]):>22.3f}" for n in names))


if __name__ == "__main__":
    main()