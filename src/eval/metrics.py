import numpy as np
from sklearn.metrics import roc_auc_score


def auc_ci(ys, scores, n_boot: int = 1000, seed: int = 0):
    """ROC-AUC with a percentile bootstrap CI, resampling clips. Returns (auc, lo, hi)."""
    ys, scores = np.asarray(ys), np.asarray(scores)
    if len(set(ys.tolist())) < 2:
        return np.nan, np.nan, np.nan
    rng, aucs = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(ys), len(ys))
        if len(set(ys[i].tolist())) == 2:
            aucs.append(roc_auc_score(ys[i], scores[i]))
    return roc_auc_score(ys, scores), *np.percentile(aucs, [2.5, 97.5])
def delta_auc_ci(ys, s_ref, s_new, n_boot: int = 1000, seed: int = 0):
    """Paired bootstrap of AUC(new) - AUC(ref) over the same clips. Returns (delta, lo, hi)."""
    ys, s_ref, s_new = np.asarray(ys), np.asarray(s_ref), np.asarray(s_new)
    rng, d = np.random.default_rng(seed), []
    for _ in range(n_boot):
        i = rng.integers(0, len(ys), len(ys))
        if len(set(ys[i].tolist())) == 2:
            d.append(roc_auc_score(ys[i], s_new[i]) - roc_auc_score(ys[i], s_ref[i]))
    return float(roc_auc_score(ys, s_new) - roc_auc_score(ys, s_ref)), *np.percentile(d, [2.5, 97.5])