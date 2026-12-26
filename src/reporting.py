"""Evaluation metrics, confusion matrix plotting, and benchmark summary helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class EvaluationMetrics:
    """Standard binary classification metrics (positive class = Fake / 1)."""

    total_samples: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float | None
    confusion_matrix: list[list[int]]
    false_positives: int
    false_negatives: int


def compute_binary_metrics(
    y_true: Iterable[int],
    fake_probs: Iterable[float],
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute classification metrics from ground-truth labels (0=Real, 1=Fake)."""
    truth = np.asarray(list(y_true), dtype=int)
    probs = np.asarray(list(fake_probs), dtype=float)

    if len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("y_true and fake_probs must be non-empty and equal length")

    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(truth, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    roc_auc: float | None = None
    if len(np.unique(truth)) == 2:
        roc_auc = round(float(roc_auc_score(truth, probs)), 4)

    return EvaluationMetrics(
        total_samples=int(len(truth)),
        accuracy=round(float(accuracy_score(truth, preds)), 4),
        precision=round(float(precision_score(truth, preds, zero_division=0)), 4),
        recall=round(float(recall_score(truth, preds, zero_division=0)), 4),
        f1=round(float(f1_score(truth, preds, zero_division=0)), 4),
        roc_auc=roc_auc,
        confusion_matrix=[[tn, fp], [fn, tp]],
        false_positives=fp,
        false_negatives=fn,
    )


def save_confusion_matrix_plot(
    cm: list[list[int]],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render and save a clean 2x2 confusion matrix PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    matrix = np.asarray(cm, dtype=int)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Real (0)", "Fake (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Label",
        xlabel="Predicted Label",
        title=title,
    )

    thresh = matrix.max() / 2.0 if matrix.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > thresh else "#0F172A",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
