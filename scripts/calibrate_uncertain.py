import src.envsetup  # noqa: F401  (must be first)
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

EPS = 1e-4


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def identity(clip: str) -> str:
    """Approximate identity group from Celeb-DF filenames (leakage-aware CV). YouTube-real clips: own group."""
    src, name = clip.split("__", 1)
    stem = name.rsplit(".", 1)[0]
    return stem.split("_")[0] if src in ("Celeb-real", "Celeb-synthesis") else f"yt_{stem}"


def ece(y, p, bins=8):
    chunks = np.array_split(np.argsort(p), bins)
    return float(sum(len(c) / len(y) * abs(y[c].mean() - p[c].mean()) for c in chunks if len(c)))


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def boot(fn, y, p, n=1000, seed=0):
    rng, v = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        v.append(fn(y[i], p[i]))
    return np.percentile(v, [2.5, 97.5])


def fit_platt(s, y):
    lr = LogisticRegression(penalty=None, max_iter=1000).fit(logit(s)[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def apply_platt(s, a, b):
    return 1 / (1 + np.exp(-(a * logit(s) + b)))


def band_row(y, p, lo, hi):
    d = np.where(p >= hi, 1, np.where(p <= lo, 0, -1))
    m = d >= 0
    acc = (d[m] == y[m]).mean() if m.any() else float("nan")
    return (m.mean(), acc, ((d == 0) & (y == 1)).sum() / (y == 1).sum(), ((d == 1) & (y == 0)).sum() / (y == 0).sum())


def reliability(ax, y, p, title, bins=8):
    chunks = [c for c in np.array_split(np.argsort(p), bins) if len(c)]
    ax.plot([0, 1], [0, 1], "--", c="gray", lw=1)
    ax.plot([p[c].mean() for c in chunks], [y[c].mean() for c in chunks], "o-")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="mean predicted P(fake)", ylabel="observed fake rate", title=title)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", type=Path, default=Path("results/zero_shot_scores.csv"))
    ap.add_argument("--model", default="effnet_b0_ffpp")
    ap.add_argument("--plot", type=Path, default=Path("docs/calibration_celebdf_effnet.png"))
    ap.add_argument("--config", type=Path, default=Path("configs/calibration_effnet_b0_celebdf.json"))
    a = ap.parse_args()

    df = pd.read_csv(a.scores)
    d = df[(df["model"] == a.model) & (df["set"] == "celebdf") & (df["status"] == "ok")].reset_index(drop=True)
    s, y, groups = d["score"].to_numpy(), d["label"].to_numpy(), d["clip"].map(identity).to_numpy()
    print(f"{a.model}: {len(d)} Celeb-DF clips ({int(y.sum())} fake), {len(set(groups))} identity groups")

    p_cal = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(s, y, groups):
        pa, pb = fit_platt(s[tr], y[tr])
        p_cal[te] = apply_platt(s[te], pa, pb)

    print(f"\n{'':<22}{'ECE [95% CI]':>22}{'Brier':>8}")
    for name, p in (("raw score", s), ("Platt (out-of-fold)", p_cal)):
        lo, hi = boot(ece, y, p)
        print(f"{name:<22}{f'{ece(y, p):.3f} [{lo:.3f}, {hi:.3f}]':>22}{brier(y, p):>8.3f}")

    print(f"\n{'band':<14}{'coverage':>9}{'acc|decided':>13}{'fake->real':>12}{'real->fake':>12}")
    for lo, hi in ((0.5, 0.5), (0.35, 0.65), (0.25, 0.75), (0.15, 0.85)):
        c, acc, fr, rf = band_row(y, p_cal, lo, hi)
        print(f"{f'[{lo}, {hi}]':<14}{c:>9.0%}{acc:>13.0%}{fr:>12.0%}{rf:>12.0%}")

    print(f"\n{'coverage':<10}{'accuracy (most confident first)':>34}")
    order = np.argsort(-np.abs(p_cal - 0.5))
    for cov in (1.0, 0.8, 0.6, 0.4, 0.2):
        idx = order[: max(1, int(round(cov * len(y))))]
        print(f"{cov:<10.0%}{((p_cal[idx] >= 0.5) == y[idx]).mean():>34.0%}")

    print(f"\nconfident errors (out-of-fold): fakes with p<=0.1: {int(((p_cal <= 0.1) & (y == 1)).sum())}, "
          f"reals with p>=0.9: {int(((p_cal >= 0.9) & (y == 0)).sum())}")

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    reliability(ax[0], y, s, "raw score")
    reliability(ax[1], y, p_cal, "Platt, out-of-fold")
    a.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.plot, dpi=130)

    ca, cb = fit_platt(s, y)
    a.config.parent.mkdir(parents=True, exist_ok=True)
    a.config.write_text(json.dumps(dict(
        model=a.model, method="platt on logit(clip median score)", a=ca, b=cb, n_clips=int(len(y)),
        fit_on="Celeb-DF v2 official-test subset (100 real, 100 fake); valid for similar data only"), indent=2))
    print(f"\nfinal calibrator: a={ca:.3f}, b={cb:.3f} -> {a.config}\nplot -> {a.plot}")


if __name__ == "__main__":
    main()
