import numpy as np
from src.pipeline.aggregate import agg_smoothed_topk, agg_topk, agg_trimmed, smooth


def test_isolated_spike_is_suppressed():
    p = np.array([0.1] * 8 + [1.0] + [0.1] * 7)
    assert agg_smoothed_topk(p) < 0.2 < agg_topk(p)


def test_topk_with_one_frame_is_max():
    assert agg_topk(np.array([0.1, 0.9, 0.2]), frac=0.1) == 0.9


def test_trimmed_ignores_extremes():
    assert agg_trimmed(np.array([0.0, 0.5, 0.5, 0.5, 1.0]), 0.2) == 0.5


def test_smooth_preserves_length():
    assert len(smooth(np.arange(10) / 10)) == 10
def test_smooth_does_not_leak_neighbour_into_boundary():
    p = np.array([0.06, 0.49, 0.10, 0.10, 0.10])
    s = smooth(p)
    assert s[0] == 0.06      # reflect padding would give 0.49
    assert s[1] == 0.10      # the interior spike is still suppressed