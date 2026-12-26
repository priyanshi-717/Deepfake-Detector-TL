from __future__ import annotations

from pathlib import Path

import pytest

from src.reporting import (
    compute_binary_metrics,
    compute_threshold_sweep,
    save_confusion_matrix_plot,
    save_roc_curve_plot,
)


def test_compute_binary_metrics_values() -> None:
    y_true = [0, 0, 1, 1]
    probs = [0.1, 0.6, 0.4, 0.9]
    metrics = compute_binary_metrics(y_true, probs, threshold=0.5)

    assert metrics.total_samples == 4
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 0.5
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.confusion_matrix == [[1, 1], [1, 1]]
    assert metrics.roc_auc == 0.75


def test_compute_binary_metrics_invalid_input() -> None:
    with pytest.raises(ValueError):
        compute_binary_metrics([], [])


def test_compute_threshold_sweep() -> None:
    y_true = [0, 0, 1, 1]
    probs = [0.2, 0.45, 0.55, 0.85]
    sweep = compute_threshold_sweep(y_true, probs, thresholds=[0.3, 0.5, 0.8])
    assert len(sweep) == 3
    assert sweep[0]["threshold"] == 0.3
    assert sweep[1]["threshold"] == 0.5
    assert sweep[1]["accuracy"] == 1.0
    assert sweep[1]["f1"] == 1.0
    assert sweep[2]["recall"] == 0.5

    with pytest.raises(ValueError):
        compute_threshold_sweep(y_true, probs, thresholds=[])


def test_save_confusion_matrix_plot_creates_png(tmp_path: Path) -> None:
    out = save_confusion_matrix_plot([[5, 1], [2, 6]], tmp_path / "cm.png")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_save_roc_curve_plot_creates_png_for_binary_and_single_class(tmp_path: Path) -> None:
    binary_out = save_roc_curve_plot([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9], tmp_path / "roc.png")
    assert binary_out.exists()
    assert binary_out.stat().st_size > 1000

    single_out = save_roc_curve_plot([1, 1, 1], [0.2, 0.6, 0.9], tmp_path / "roc_single.png")
    assert single_out.exists()
    assert single_out.stat().st_size > 1000
