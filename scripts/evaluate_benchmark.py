"""Evaluate a local manifest with the pinned models using python -m scripts.evaluate_benchmark."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

from scripts.setup_yunet import NAME, REVISION, SHA256, SIZE
from src.benchmark_evaluation import (
    DEFAULT_BENCHMARK_FRAMES, ModelIdentity, evaluate, serialize_report,
)
from src.benchmark_manifest import ManifestError, load_manifest
from src.classifier import ArtifactError, FaceClassifier
from src.classifier.artifacts import DEFAULT_ARTIFACT_DIR, MODEL_ID, MODEL_REVISION
from src.preprocessing import DEFAULT_MODEL_PATH, MAX_SAMPLE_COUNT, FaceDetector
from src.video_pipeline import VideoDetectionPipeline


def _load_pipeline(yunet_path: Path, artifact_dir: Path) -> VideoDetectionPipeline:
    with yunet_path.open("rb") as stream:
        weights = stream.read(SIZE + 1)
    if len(weights) != SIZE or hashlib.sha256(weights).hexdigest() != SHA256:
        raise ArtifactError("YuNet weights do not match the pinned size and SHA-256")
    return VideoDetectionPipeline(FaceDetector(yunet_path), FaceClassifier(artifact_dir))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output", type=Path, help="New JSON report in an existing directory")
    parser.add_argument("--data-kind", choices=("benchmark", "controlled_synthetic"), required=True)
    parser.add_argument("--frames", type=int, default=DEFAULT_BENCHMARK_FRAMES)
    parser.add_argument("--yunet", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACT_DIR)
    args = parser.parse_args(argv)
    if not 1 <= args.frames <= MAX_SAMPLE_COUNT:
        parser.error(f"--frames must be between 1 and {MAX_SAMPLE_COUNT}")
    if args.output.exists() or args.output.is_symlink():
        parser.error("output already exists")
    if not args.output.parent.is_dir():
        parser.error("output parent must be an existing directory")
    try:
        manifest = load_manifest(args.manifest, args.dataset_root)
    except (ManifestError, OSError) as exc:
        parser.error(str(exc))

    started = perf_counter()
    pipeline = _load_pipeline(args.yunet, args.artifacts)
    initialization_seconds = perf_counter() - started
    model = ModelIdentity(MODEL_ID, MODEL_REVISION, NAME, REVISION, SHA256)
    report = evaluate(
        manifest, pipeline, model=model, data_kind=args.data_kind, num_frames=args.frames,
        initialization_seconds=initialization_seconds,
    )
    payload = serialize_report(report)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


if __name__ == "__main__":
    main()
