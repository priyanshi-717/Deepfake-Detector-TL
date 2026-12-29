"""Score a benchmark manifest using the Phase 6 video backend."""

from collections import Counter
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
import json
import platform
from statistics import median
from time import perf_counter
from typing import Callable, Literal, Protocol

import cv2
import numpy as np

from .benchmark_manifest import BenchmarkManifest, BenchmarkSample, Label, resolve_video_path
from .classifier import InferenceError
from .preprocessing.face_detector import FaceDetectionError
from .preprocessing.video_processor import MAX_SAMPLE_COUNT, VideoProcessingError
from .video_pipeline import VideoDetectionResult

DEFAULT_BENCHMARK_FRAMES = 8
FAKE_THRESHOLD = 0.50
_AGGREGATION = (
    "Select the highest-Fake face per sampled frame (first in detector order on ties). "
    "Average its paired scores with equal weight across classified frames."
)

Status = Literal["predicted", "no_face", "invalid_input", "execution_failure"]
DataKind = Literal["benchmark", "controlled_synthetic"]
_STATUSES = ("predicted", "no_face", "invalid_input", "execution_failure")


class VideoProcessor(Protocol):
    def process(self, path: Path, num_frames: int) -> VideoDetectionResult: ...


@dataclass(frozen=True)
class ModelIdentity:
    identifier: str
    revision: str | None
    detector_identifier: str
    detector_revision: str | None = None
    detector_sha256: str | None = None


@dataclass(frozen=True)
class VideoEvaluation:
    sample: BenchmarkSample
    status: Status
    latency_seconds: float
    prediction: Label | None = None
    real_score: float | None = None
    fake_score: float | None = None
    sampled_frames: int | None = None
    classified_frames: int | None = None
    no_face_frames: int | None = None
    classified_faces: int | None = None
    detection_coverage: float | None = None
    error_type: str | None = None
    error_message: str | None = None


def _evaluate_video(
    manifest: BenchmarkManifest, sample: BenchmarkSample,
    pipeline: VideoProcessor, num_frames: int, clock: Callable[[], float],
) -> VideoEvaluation:
    path = resolve_video_path(manifest.dataset_root, sample.video_path)
    started = clock()
    try:
        result = pipeline.process(path, num_frames=num_frames)
    except (VideoProcessingError, FileNotFoundError, FaceDetectionError, InferenceError) as exc:
        status: Status = (
            "invalid_input" if isinstance(exc, (VideoProcessingError, FileNotFoundError))
            else "execution_failure"
        )
        # Phase 6 includes local paths in some input errors.
        message = str(exc).replace(str(path), sample.video_path)
        return VideoEvaluation(
            sample, status, clock() - started, error_type=type(exc).__name__, error_message=message,
        )

    elapsed = clock() - started
    summary = result.summary
    scores = summary.scores
    prediction: Label | None = None
    if scores is not None:
        prediction = "Fake" if scores.fake_score >= FAKE_THRESHOLD else "Real"
    return VideoEvaluation(
        sample, "no_face" if prediction is None else "predicted", elapsed,
        prediction=prediction,
        real_score=scores.real_score if scores is not None else None,
        fake_score=scores.fake_score if scores is not None else None,
        sampled_frames=summary.sampled_frames,
        classified_frames=summary.classified_frames,
        no_face_frames=summary.no_face_frames,
        classified_faces=summary.classified_faces,
        detection_coverage=summary.detection_coverage,
    )


def _rate(numerator: int, denominator: int) -> dict:
    return {
        "numerator": numerator, "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def _latency(values: list[float]) -> dict:
    return {
        "count": len(values),
        "min_seconds": min(values, default=None),
        "median_seconds": median(values) if values else None,
        "max_seconds": max(values, default=None),
    }


def _summarize(results: list[VideoEvaluation]) -> dict:
    outcomes = Counter((row.sample.label, row.prediction) for row in results)
    statuses = Counter(row.status for row in results)
    support = Counter(row.sample.label for row in results)
    total = len(results)
    covered = statuses["predicted"]
    tn, fp = outcomes["Real", "Real"], outcomes["Real", "Fake"]
    fn, tp = outcomes["Fake", "Real"], outcomes["Fake", "Fake"]
    correct = tp + tn
    return {
        "manifest_count": total,
        "counts_by_status": {status: statuses[status] for status in _STATUSES},
        "counts_by_label": {label: support[label] for label in ("Real", "Fake")},
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "confusion_matrix": {
            "row_labels": ["Real", "Fake"],
            "column_labels": ["Real", "Fake"],
            "counts": [[tn, fp], [fn, tp]],
            "no_prediction_by_true_label": {
                label: outcomes[label, None] for label in ("Real", "Fake")
            },
        },
        "metrics": {
            "prediction_accuracy": _rate(correct, covered),
            "precision": _rate(tp, tp + fp),
            "recall": _rate(tp, tp + fn),
            "f1": _rate(2 * tp, 2 * tp + fp + fn),
            "end_to_end_correct_rate": _rate(correct, total),
            "prediction_coverage": _rate(covered, total),
            "no_face_abstention_rate": _rate(statuses["no_face"], total),
            "invalid_input_rate": _rate(statuses["invalid_input"], total),
            "execution_failure_rate": _rate(statuses["execution_failure"], total),
            "prediction_coverage_by_label": {
                label: _rate(support[label] - outcomes[label, None], support[label])
                for label in ("Real", "Fake")
            },
        },
        "latency": {
            "all_samples": _latency([row.latency_seconds for row in results]),
            "by_status": {
                status: _latency([row.latency_seconds for row in results if row.status == status])
                for status in _STATUSES
            },
        },
    }


def _environment() -> dict:
    versions = {"opencv": cv2.__version__, "numpy": np.__version__}
    for name in ("torch", "transformers", "safetensors"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {
        "python": platform.python_version(), "os": platform.system(),
        "os_release": platform.release(), "machine": platform.machine(),
        "packages": versions,
    }


def evaluate(
    manifest: BenchmarkManifest, pipeline: VideoProcessor, *,
    model: ModelIdentity, data_kind: DataKind, num_frames: int = DEFAULT_BENCHMARK_FRAMES,
    initialization_seconds: float | None = None, clock: Callable[[], float] = perf_counter,
) -> dict:
    """Evaluate serially using one initialized backend and return a JSON-ready report."""
    if type(num_frames) is not int or not 1 <= num_frames <= MAX_SAMPLE_COUNT:
        raise ValueError(f"num_frames must be between 1 and {MAX_SAMPLE_COUNT}")
    if data_kind not in ("benchmark", "controlled_synthetic"):
        raise ValueError("data_kind must be benchmark or controlled_synthetic")
    started = clock()
    results = [
        _evaluate_video(manifest, sample, pipeline, num_frames, clock) for sample in manifest.samples
    ]
    elapsed = clock() - started
    return {
        "schema_version": 1,
        "manifest": {"filename": manifest.filename, "sha256": manifest.sha256},
        "dataset_splits": [
            {"dataset": dataset, "split": split}
            for dataset, split in sorted({(row.sample.dataset, row.sample.split) for row in results})
        ],
        "model": asdict(model),
        "configuration": {
            "data_kind": data_kind, "requested_frames": num_frames, "execution": "serial",
            "sample_order": "manifest",
            "positive_label": "Fake", "fake_threshold": FAKE_THRESHOLD,
            "decision_rule": "Fake if aggregate Fake score >= threshold, otherwise Real",
            "aggregation": _AGGREGATION,
        },
        "environment": _environment(),
        "timing": {
            "initialization_seconds": initialization_seconds, "evaluation_seconds": elapsed,
            "clock": "monotonic wall time in seconds",
        },
        "summary": _summarize(results),
        "results": [asdict(row) for row in results],
    }


def serialize_report(report: dict) -> str:
    """Return a stable JSON representation for a fixed report, including its timings."""
    return json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
