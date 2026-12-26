"""Evaluation metrics, threshold sweeps, and plotting helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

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
    roc_curve,
)

_DEFAULT_THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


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


def _validate_binary_inputs(
    y_true: Iterable[int],
    fake_probs: Iterable[float],
) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(list(y_true), dtype=int)
    probs = np.asarray(list(fake_probs), dtype=float)
    if len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("y_true and fake_probs must be non-empty and equal length")
    return truth, probs


def _threshold_metrics(
    truth: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float, list[list[int]]]:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(truth, preds, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    acc = round(float(accuracy_score(truth, preds)), 4)
    prec = round(float(precision_score(truth, preds, zero_division=0)), 4)
    rec = round(float(recall_score(truth, preds, zero_division=0)), 4)
    f1 = round(float(f1_score(truth, preds, zero_division=0)), 4)
    return acc, prec, rec, f1, [[tn, fp], [fn, tp]]


def compute_binary_metrics(
    y_true: Iterable[int],
    fake_probs: Iterable[float],
    threshold: float = 0.5,
) -> EvaluationMetrics:
    """Compute classification metrics from ground-truth labels (0=Real, 1=Fake)."""
    truth, probs = _validate_binary_inputs(y_true, fake_probs)
    acc, prec, rec, f1, cm = _threshold_metrics(truth, probs, threshold)

    roc_auc: float | None = None
    if len(np.unique(truth)) == 2:
        roc_auc = round(float(roc_auc_score(truth, probs)), 4)

    return EvaluationMetrics(
        total_samples=int(len(truth)),
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=roc_auc,
        confusion_matrix=cm,
        false_positives=cm[0][1],
        false_negatives=cm[1][0],
    )


def compute_threshold_sweep(
    y_true: Iterable[int],
    fake_probs: Iterable[float],
    thresholds: Sequence[float] | None = None,
) -> list[dict[str, float]]:
    """Compute accuracy, precision, recall, and F1 across a sequence of thresholds."""
    truth, probs = _validate_binary_inputs(y_true, fake_probs)
    sweep_values = list(_DEFAULT_THRESHOLDS if thresholds is None else thresholds)
    if not sweep_values:
        raise ValueError("thresholds must not be empty")

    rows: list[dict[str, float]] = []
    for threshold in sweep_values:
        t_val = float(threshold)
        acc, prec, rec, f1, cm = _threshold_metrics(truth, probs, t_val)
        rows.append(
            {
                "threshold": round(t_val, 4),
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "false_positives": cm[0][1],
                "false_negatives": cm[1][0],
            }
        )
    return rows


def save_confusion_matrix_plot(
    cm: list[list[int]],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Render and save a 2x2 confusion matrix PNG."""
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


def save_roc_curve_plot(
    y_true: Iterable[int],
    fake_probs: Iterable[float],
    output_path: str | Path,
    title: str = "ROC Curve",
) -> Path:
    """Render and save an ROC curve PNG from binary ground truth and fake probabilities."""
    truth, probs = _validate_binary_inputs(y_true, fake_probs)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=150)
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random")

    if len(np.unique(truth)) == 2:
        fpr, tpr, _ = roc_curve(truth, probs)
        roc_auc = float(roc_auc_score(truth, probs))
        ax.plot(fpr, tpr, color="#0F766E", linewidth=2.0, label=f"AUC = {roc_auc:.3f}")
    else:
        ax.text(
            0.5,
            0.45,
            "Single class only (ROC-AUC N/A)",
            ha="center",
            va="center",
            color="#475569",
            fontsize=10,
        )

    ax.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=title,
    )
    ax.grid(alpha=0.25, linestyle=":")
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
