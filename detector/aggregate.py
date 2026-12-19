"""Combine per-frame fake scores into one video-level score."""
from typing import Sequence

import numpy as np

METHODS = ("mean", "median", "topk")


def aggregate(scores: Sequence[float], method: str = "mean", k: int = 3) -> float:
    s = np.asarray(list(scores), dtype=np.float64)
    if s.size == 0:
        raise ValueError("No scores to aggregate")
    if method == "mean":
        return float(s.mean())
    if method == "median":
        return float(np.median(s))
    if method == "topk":
        return float(np.sort(s)[::-1][:max(1, k)].mean())
    raise ValueError(f"Unknown aggregation method: {method}")
