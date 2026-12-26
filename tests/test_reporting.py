from __future__ import annotations

from pathlib import Path

import pytest

from src.reporting import compute_binary_metrics, save_confusion_matrix_plot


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


def test_save_confusion_matrix_plot_creates_png(tmp_path: Path) -> None:
    out = save_confusion_matrix_plot([[5, 1], [2, 6]], tmp_path / "cm.png")
    assert out.exists()
    assert out.stat().st_size > 1000
