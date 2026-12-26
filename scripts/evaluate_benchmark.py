"""Evaluate one or more models against a labeled dataset (real/ and fake/ folders)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import MODEL_REGISTRY
from src.face_detector import FaceExtractor
from src.pipeline import DeepfakeAnalyzer
from src.reporting import compute_binary_metrics, save_confusion_matrix_plot

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def collect_labeled_samples(dataset_dir: Path, max_per_class: int | None = None) -> list[tuple[Path, int]]:
    """Collect image/video files from `<dataset_dir>/real` (0) and `<dataset_dir>/fake` (1)."""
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
    parser.add_argument("--threshold", type=float, default=0.5, help="Classification threshold.")
    parser.add_argument("--max-per-class", type=int, default=None, help="Cap samples per class.")
    parser.add_argument("--device", default=None, help="Torch device override (cpu/mps/cuda).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = collect_labeled_samples(dataset_dir, max_per_class=args.max_per_class)
    if not samples:
        raise ValueError(f"No supported media files found under {dataset_dir}")

    analyzer = DeepfakeAnalyzer(
        model_keys=args.models,
        face_extractor=FaceExtractor(backend="auto"),
        threshold=args.threshold,
        device=args.device,
    )

    y_true: list[int] = []
    ensemble_probs: list[float] = []
    per_model_probs: dict[str, list[float]] = {k: [] for k in analyzer.detectors}
    records: list[dict] = []

    for path, label in samples:
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            res = analyzer.analyze_image(
                Image.open(path).convert("RGB"),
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

    report: dict = {"dataset_dir": str(dataset_dir), "threshold": args.threshold, "models": {}}
    for key, probs in per_model_probs.items():
        metrics = compute_binary_metrics(y_true, probs, threshold=args.threshold)
        cm_path = save_confusion_matrix_plot(
            metrics.confusion_matrix,
            out_dir / f"confusion_matrix_{key}.png",
            title=f"Confusion Matrix - {key}",
        )
        report["models"][key] = {**metrics.__dict__, "confusion_matrix_plot": str(cm_path)}

    if len(analyzer.detectors) > 1:
        ens_metrics = compute_binary_metrics(y_true, ensemble_probs, threshold=args.threshold)
        cm_path = save_confusion_matrix_plot(
            ens_metrics.confusion_matrix,
            out_dir / "confusion_matrix_ensemble.png",
            title="Confusion Matrix - Ensemble",
        )
        report["models"]["ensemble"] = {**ens_metrics.__dict__, "confusion_matrix_plot": str(cm_path)}

    report["misclassified_examples"] = [r for r in records if not r["correct"]][:20]
    report["samples"] = records

    summary_path = out_dir / "benchmark_report.json"
    summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation report to {summary_path}")
    for name, metrics in report["models"].items():
        print(
            f"[{name}] n={metrics['total_samples']} acc={metrics['accuracy']} "
            f"f1={metrics['f1']} fp={metrics['false_positives']} fn={metrics['false_negatives']}"
        )


if __name__ == "__main__":
    main()
