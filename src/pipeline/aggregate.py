import math

import numpy as np

_EPS = 1e-4


def _logit(p):
    p = np.clip(np.asarray(p, float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def smooth(p, w: int = 3) -> np.ndarray:
    """Rolling median over time-ordered scores (reflect-padded), suppresses isolated spikes."""
    p = np.asarray(p, float)
    if len(p) < max(w, 2):
        return p.copy()
    q = np.pad(p, w // 2, mode="edge")
    return np.array([np.median(q[i:i + w]) for i in range(len(p))])


def agg_mean(p) -> float:
    return float(np.mean(p))


def agg_median(p) -> float:
    return float(np.median(p))


def agg_trimmed(p, trim: float = 0.2) -> float:
    s, k = np.sort(np.asarray(p, float)), int(len(p) * trim)
    return float(np.mean(s[k:len(s) - k])) if len(s) - 2 * k > 0 else float(np.median(s))


def agg_topk(p, frac: float = 0.25) -> float:
    """Mean of the most suspicious `frac` of frames (at least one)."""
    k = max(1, math.ceil(len(p) * frac))
    return float(np.mean(np.sort(np.asarray(p, float))[-k:]))


def agg_logit_mean(p) -> float:
    return float(1 / (1 + np.exp(-np.mean(_logit(p)))))


def agg_smoothed_topk(p, frac: float = 0.25, w: int = 3) -> float:
    """Outlier-robust top-k: median-filter the timeline first so one glitchy frame cannot dominate."""
    return agg_topk(smooth(p, w), frac)


AGGREGATORS = {"mean": agg_mean, "median": agg_median, "trimmed20": agg_trimmed,
               "topk25": agg_topk, "logit_mean": agg_logit_mean, "smooth_topk25": agg_smoothed_topk}


def timeline(t_s, p, thr: float = 0.5, w: int = 3) -> dict:
    """Per-frame series for the UI: raw score, smoothed score, and a flag where smoothed >= thr."""
    p = np.asarray(p, float)
    sm = smooth(p, w)
    return {"t_s": [float(t) for t in t_s], "p_fake": p.tolist(),
            "smoothed": sm.tolist(), "flagged": (sm >= thr).tolist()}
DEFAULT_AGGREGATOR = "median"