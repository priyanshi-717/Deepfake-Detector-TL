"""Evaluate one or more models against a labeled dataset (real/ and fake/ folders)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import MODEL_REGISTRY
from src.face_detector import FaceExtractor, open_rgb_image
from src.pipeline import DeepfakeAnalyzer
from src.reporting import (
    compute_binary_metrics,
    compute_threshold_sweep,
    save_confusion_matrix_plot,
    save_roc_curve_plot,
)
from src.video_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


def collect_labeled_samples(dataset_dir: Path, max_per_class: int | None = None) -> list[tuple[Path, int]]:
    """Collect image/video files from `<dataset_dir>/real` (0) and `<dataset_dir>/fake` (1)."""
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    samples: list[tuple[Path, int]] = []
    for folder_name, label in (("real", 0), ("fake", 1)):
        class_dir = dataset_dir / folder_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected class directory does not exist: {class_dir}")
        class_files = sorted(
            p
            for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)
        )
        if max_per_class is not None and max_per_class > 0:
            class_files = class_files[:max_per_class]
        samples.extend((p, label) for p in class_files)
    return samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark deepfake models on real/ and fake/ media.")
    parser.add_argument("dataset_dir", help="Root folder containing real/ and fake/ subdirectories.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["community_vit", "siglip_v1"],
        help=f"Model keys ({', '.join(MODEL_REGISTRY.keys())}) or HuggingFace repo IDs.",
    )
    parser.add_argument("--output-dir", default="reports", help="Directory for JSON report and plots.")
    parser.add_argument("--num-frames", type=int, default=12, help="Frames sampled per video.")
    parser.add_argument(
        "--aggregation",
        choices=["top_k_mean", "mean", "max"],
        default="top_k_mean",
        help="Video score aggregation method.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold.")
    parser.add_argument("--margin", type=float, default=0.35, help="Face crop padding ratio.")
    parser.add_argument(
        "--backend",
        choices=["auto", "mediapipe", "haar"],
        default="auto",
        help="Face detection backend.",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        type=float,
        default=None,
        help="Optional space-separated ensemble weights matching --models order.",
    )
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap samples per class.")
    parser.add_argument("--device", default=None, help="Torch device override (cpu/mps/cuda).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_weights: dict[str, float] | None = None
    if args.weights is not None:
        if len(args.weights) != len(args.models):
            raise ValueError("--weights count must match --models count")
        model_weights = dict(zip(args.models, args.weights))

    samples = collect_labeled_samples(dataset_dir, max_per_class=args.max_per_class)
    if not samples:
        raise ValueError(f"No supported media files found under {dataset_dir}")

    y_true: list[int] = []
    ensemble_probs: list[float] = []
    records: list[dict] = []

    with FaceExtractor(backend=args.backend, margin_ratio=args.margin) as extractor:
        analyzer = DeepfakeAnalyzer(
            model_keys=args.models,
            face_extractor=extractor,
            threshold=args.threshold,
            device=args.device,
            model_weights=model_weights,
        )
        per_model_probs: dict[str, list[float]] = {k: [] for k in analyzer.detectors}

        for path, label in samples:
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                res = analyzer.analyze_image(
                    open_rgb_image(path),
                    largest_only=True,
                    fallback_to_full_frame=True,
                    include_forensics=False,
                )
                fake_prob = res.fake_probability
                summaries = res.model_summaries
            else:
                res = analyzer.analyze_video(
                    path,
                    num_frames=args.num_frames,
                    aggregation_mode=args.aggregation,
                    fallback_to_full_frame=True,
                )
                fake_prob = res.fake_probability
                summaries = res.model_summaries

            y_true.append(label)
            ensemble_probs.append(fake_prob)
            for key in analyzer.detectors:
                per_model_probs[key].append(summaries.get(key, fake_prob))

            pred_label = 1 if fake_prob >= args.threshold else 0
            records.append(
                {
                    "file": str(path.relative_to(dataset_dir)),
                    "actual": "Fake" if label == 1 else "Real",
                    "predicted": "Fake" if pred_label == 1 else "Real",
                    "correct": pred_label == label,
                    "ensemble_fake_prob": fake_prob,
                    "model_scores": summaries,
                }
            )

    report: dict = {
        "dataset_dir": str(dataset_dir),
        "threshold": args.threshold,
        "margin": args.margin,
        "backend": args.backend,
        "aggregation": args.aggregation,
        "num_frames": args.num_frames,
        "model_weights": model_weights,
        "models": {},
    }
    for key, probs in per_model_probs.items():
        metrics = compute_binary_metrics(y_true, probs, threshold=args.threshold)
        cm_path = save_confusion_matrix_plot(
            metrics.confusion_matrix,
            out_dir / f"confusion_matrix_{key}.png",
            title=f"Confusion Matrix - {key}",
        )
        roc_path = save_roc_curve_plot(
            y_true,
            probs,
            out_dir / f"roc_curve_{key}.png",
            title=f"ROC Curve - {key}",
        )
        report["models"][key] = {
            **metrics.__dict__,
            "confusion_matrix_plot": str(cm_path),
            "roc_curve_plot": str(roc_path),
        }

    if len(per_model_probs) > 1:
        ens_metrics = compute_binary_metrics(y_true, ensemble_probs, threshold=args.threshold)
        cm_path = save_confusion_matrix_plot(
            ens_metrics.confusion_matrix,
            out_dir / "confusion_matrix_ensemble.png",
            title="Confusion Matrix - Ensemble",
        )
        roc_path = save_roc_curve_plot(
            y_true,
            ensemble_probs,
            out_dir / "roc_curve_ensemble.png",
            title="ROC Curve - Ensemble",
        )
        report["models"]["ensemble"] = {
            **ens_metrics.__dict__,
            "confusion_matrix_plot": str(cm_path),
            "roc_curve_plot": str(roc_path),
        }

    report["threshold_sweep"] = compute_threshold_sweep(y_true, ensemble_probs)
    report["misclassified_examples"] = [r for r in records if not r["correct"]][:20]
    report["samples"] = records

    summary_path = out_dir / "benchmark_report.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation report to {summary_path}")
    for name, metrics in report["models"].items():
        print(
            f"[{name}] n={metrics['total_samples']} acc={metrics['accuracy']} "
            f"f1={metrics['f1']} roc_auc={metrics['roc_auc']} "
            f"fp={metrics['false_positives']} fn={metrics['false_negatives']}"
        )


if __name__ == "__main__":
    main()
