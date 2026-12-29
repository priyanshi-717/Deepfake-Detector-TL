import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from scripts import evaluate_benchmark
from src import video_pipeline
from src.benchmark_evaluation import ModelIdentity, evaluate, serialize_report
from src.benchmark_manifest import ManifestError, load_manifest
from src.classifier import ArtifactError, ClassificationResult, InferenceError
from src.preprocessing import (
    FaceDetection, FaceDetectionError, SampledFrame, VideoMetadata, VideoProcessingError, VideoSample,
)
from src.video_aggregation import VideoSummary
from src.video_pipeline import VideoDetectionPipeline, VideoDetectionResult

MODEL = ModelIdentity("controlled-test-double", None, "controlled-detector")
METADATA = VideoMetadata(4, 1.0, 6, 6, 4.0, 4)


def entry(sample_id="clip-1", **fields):
    return {
        "sample_id": sample_id, "video_path": f"group/{sample_id}.mp4", "label": "Real",
        "dataset": "synthetic-fixture", "split": "test", **fields,
    }


def write_manifest(root, entries):
    path = root / "manifest.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def result(fake_score=None):
    scores = ClassificationResult(1.0 - fake_score, fake_score) if fake_score is not None else None
    classified = 2 if scores is not None else 0
    summary = VideoSummary(4, classified, 4 - classified, classified, classified / 4, scores, None)
    return VideoDetectionResult(METADATA, (), summary)


def run(root, entries, outcomes):
    manifest = load_manifest(write_manifest(root, entries), root)
    pipeline = Mock(spec=VideoDetectionPipeline)
    pipeline.process.side_effect = outcomes
    ticks = iter(range(2 * len(entries) + 2))
    report = evaluate(
        manifest, pipeline, model=MODEL, data_kind="controlled_synthetic",
        clock=lambda: float(next(ticks)),
    )
    return report, pipeline


def test_manifest_preserves_order_provenance_and_nulls(tmp_path):
    first = entry("z", source_group="fictional-source", manipulation=None)
    second = entry("a", dataset="synthetic-second", split="validation", label="Fake")
    path = write_manifest(tmp_path, [first, second])
    manifest = load_manifest(path, tmp_path)
    assert manifest.filename == "manifest.json"
    assert manifest.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert [sample.sample_id for sample in manifest.samples] == ["z", "a"]
    assert manifest.samples[0].video_path == "group/z.mp4"
    assert manifest.samples[0].source_group == "fictional-source"
    assert manifest.samples[0].manipulation is None
    assert manifest.samples[1].source_group is None


@pytest.mark.parametrize("content", [
    b"not JSON", b"\xff", b"[]", b"{}", b"[null]", b"[{}]",
    b'[{"sample_id":"a","sample_id":"b"}]',
])
def test_malformed_manifest(tmp_path, content):
    path = tmp_path / "manifest.json"
    path.write_bytes(content)
    with pytest.raises(ManifestError):
        load_manifest(path, tmp_path)


@pytest.mark.parametrize("fields", [
    {"label": "fake"}, {"label": None}, {"sample_id": ""},
    {"dataset": " padded "}, {"split": 1}, {"source_group": []},
    {"source_group": ""}, {"manipulation": False}, {"extra": "field"},
    {"dataset": "\ud800"}, {"sample_id": "line\nbreak"},
])
def test_invalid_manifest_fields(tmp_path, fields):
    candidate = {**entry(), **fields}
    with pytest.raises(ManifestError, match="entry 1"):
        load_manifest(write_manifest(tmp_path, [candidate]), tmp_path)


def test_dataset_root_must_exist(tmp_path):
    path = write_manifest(tmp_path, [entry()])
    with pytest.raises(ManifestError, match="Dataset root"):
        load_manifest(path, tmp_path / "absent")


@pytest.mark.parametrize("second, error", [
    (entry("clip-1", video_path="second.mp4"), "Duplicate sample ID"),
    (entry("other", video_path="group/clip-1.mp4"), "Duplicate video path"),
    (entry("other", video_path="Group/CLIP-1.mp4"), "Duplicate video path"),
])
def test_duplicate_ids_and_paths(tmp_path, second, error):
    with pytest.raises(ManifestError, match=error):
        load_manifest(write_manifest(tmp_path, [entry(), second]), tmp_path)


@pytest.mark.parametrize("unsafe", [
    "../outside.mp4", "group/../../outside.mp4", "/absolute.mp4", "C:/absolute.mp4",
    "C:relative.mp4", "//server/share/clip.mp4", r"group\clip.mp4", "./clip.mp4",
    "group//clip.mp4", "group/clip.mp4:stream", "NUL.mp4", "group./clip.mp4",
    "group/clip?.mp4", "group/clip.mp4/", "group\x00/clip.mp4",
])
def test_unsafe_paths(tmp_path, unsafe):
    with pytest.raises(ManifestError, match="video_path|Unsafe relative video path"):
        load_manifest(write_manifest(tmp_path, [entry(video_path=unsafe)]), tmp_path)


def test_rejects_external_links_and_resolved_aliases(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    resolve = Path.resolve

    def resolve_link(path):
        aliases = {
            root / "outside" / "clip.mp4": tmp_path / "outside.mp4",
            root / "alias.mp4": root / "plain.mp4",
        }
        return resolve(aliases.get(path, path))

    monkeypatch.setattr(Path, "resolve", resolve_link)
    with pytest.raises(ManifestError, match="escapes"):
        load_manifest(write_manifest(tmp_path, [entry(video_path="outside/clip.mp4")]), root)
    with pytest.raises(ManifestError, match="Duplicate video path"):
        load_manifest(write_manifest(tmp_path, [
            entry(video_path="plain.mp4"), entry("alias", video_path="alias.mp4"),
        ]), root)


def test_rechecks_path_containment_before_dispatch(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    manifest = load_manifest(write_manifest(tmp_path, [entry(video_path="clip.mp4")]), root)
    resolve = Path.resolve

    def resolve_redirected_path(path):
        return resolve(tmp_path / "outside.mp4" if path == root / "clip.mp4" else path)

    monkeypatch.setattr(Path, "resolve", resolve_redirected_path)
    pipeline = Mock(spec=VideoDetectionPipeline)
    with pytest.raises(ManifestError, match="escapes"):
        evaluate(manifest, pipeline, model=MODEL, data_kind="controlled_synthetic")
    pipeline.process.assert_not_called()


@pytest.mark.parametrize("score, label", [
    (0.0, "Real"), (0.4999999, "Real"), (0.5, "Fake"), (0.5000001, "Fake"), (1.0, "Fake"),
])
def test_threshold_and_preserved_scores(tmp_path, score, label):
    report, _ = run(tmp_path, [entry()], [result(score)])
    row, = report["results"]
    assert row["prediction"] == label
    assert row["status"] == "predicted"
    assert row["fake_score"] == score
    assert row["real_score"] == 1.0 - score
    assert row["sampled_frames"] == 4
    assert row["classified_frames"] == row["no_face_frames"] == row["classified_faces"] == 2
    assert row["detection_coverage"] == 0.5
    assert report["configuration"]["fake_threshold"] == 0.5


def test_metrics_mixed_outcomes_and_order(tmp_path):
    cases = [
        ("z", "Real", result(0.1)), ("c", "Real", result(0.9)),
        ("t", "Fake", result(0.5)), ("a", "Fake", result(0.8)),
        ("n", "Fake", result(0.4)), ("blank", "Fake", result()),
        ("decoder", "Real", VideoProcessingError("bad video")),
        ("inference", "Fake", InferenceError("bad scores")),
        ("missing", "Real", FileNotFoundError("missing input")),
        ("detector", "Real", FaceDetectionError("detection failed")),
        ("last", "Real", result(0.2)),
    ]
    report, pipeline = run(
        tmp_path, [entry(sample_id, label=label) for sample_id, label, _ in cases],
        [outcome for _, _, outcome in cases],
    )
    summary = report["summary"]
    assert summary["manifest_count"] == 11
    assert summary["confusion_matrix"] == {
        "row_labels": ["Real", "Fake"], "column_labels": ["Real", "Fake"],
        "counts": [[2, 1], [1, 2]],
        "no_prediction_by_true_label": {"Real": 3, "Fake": 2},
    }
    assert [summary[key] for key in (
        "true_positive", "true_negative", "false_positive", "false_negative",
    )] == [2, 2, 1, 1]
    assert summary["counts_by_status"] == {
        "predicted": 6, "no_face": 1, "invalid_input": 2, "execution_failure": 2,
    }
    for key, numerator, denominator in [
        ("prediction_accuracy", 4, 6), ("precision", 2, 3), ("recall", 2, 3),
        ("f1", 4, 6), ("end_to_end_correct_rate", 4, 11), ("prediction_coverage", 6, 11),
        ("no_face_abstention_rate", 1, 11), ("invalid_input_rate", 2, 11),
        ("execution_failure_rate", 2, 11),
    ]:
        assert summary["metrics"][key] == {
            "numerator": numerator, "denominator": denominator, "value": numerator / denominator,
        }
    assert summary["metrics"]["prediction_coverage_by_label"] == {
        "Real": {"numerator": 3, "denominator": 6, "value": 0.5},
        "Fake": {"numerator": 3, "denominator": 5, "value": 0.6},
    }
    assert summary["latency"]["all_samples"] == {
        "count": 11, "min_seconds": 1.0, "median_seconds": 1.0, "max_seconds": 1.0,
    }
    assert summary["latency"]["by_status"]["execution_failure"]["count"] == 2
    assert [row["sample"]["sample_id"] for row in report["results"]] == [
        sample_id for sample_id, _, _ in cases
    ]
    assert [call.args[0].name for call in pipeline.process.call_args_list] == [
        f"{sample_id}.mp4" for sample_id, _, _ in cases
    ]
    assert all(call.kwargs == {"num_frames": 8} for call in pipeline.process.call_args_list)
    blank, invalid, failed = report["results"][5:8]
    assert blank["status"] == "no_face"
    assert blank["detection_coverage"] == 0.0 and blank["sampled_frames"] == 4
    assert blank["prediction"] is blank["fake_score"] is blank["error_type"] is None
    assert invalid["status"] == "invalid_input" and invalid["sampled_frames"] is None
    assert failed["status"] == "execution_failure" and failed["error_type"] == "InferenceError"
    assert failed["prediction"] is failed["fake_score"] is None


def test_no_predictions_and_absent_class_have_null_denominators(tmp_path):
    report, _ = run(tmp_path, [entry()], [result()])
    summary = report["summary"]
    for key in ("prediction_accuracy", "precision", "recall", "f1"):
        assert summary["metrics"][key] == {"numerator": 0, "denominator": 0, "value": None}
    assert summary["metrics"]["prediction_coverage_by_label"]["Fake"]["value"] is None
    assert summary["metrics"]["prediction_coverage"]["value"] == 0.0
    assert summary["metrics"]["no_face_abstention_rate"]["value"] == 1.0
    assert summary["latency"]["by_status"]["predicted"] == {
        "count": 0, "min_seconds": None, "median_seconds": None, "max_seconds": None,
    }


def test_f1_zero_when_false_negatives_exist_without_positive_predictions(tmp_path):
    report, _ = run(tmp_path, [entry(label="Fake")], [result(0.1)])
    metrics = report["summary"]["metrics"]
    assert metrics["precision"]["value"] is None
    assert metrics["recall"]["value"] == metrics["f1"]["value"] == 0.0


@pytest.mark.parametrize("error", [RuntimeError("bug"), ValueError("bug"), ArtifactError("setup")])
def test_unexpected_and_systemic_errors_propagate(tmp_path, error):
    with pytest.raises(type(error), match=str(error)):
        run(tmp_path, [entry()], [error])


@pytest.mark.parametrize("frames", [0, 33, True, 1.5])
def test_rejects_invalid_frame_count_before_processing(tmp_path, frames):
    manifest = load_manifest(write_manifest(tmp_path, [entry()]), tmp_path)
    pipeline = Mock(spec=VideoDetectionPipeline)
    with pytest.raises(ValueError, match="num_frames"):
        evaluate(manifest, pipeline, model=MODEL, data_kind="controlled_synthetic", num_frames=frames)
    pipeline.process.assert_not_called()


def test_real_phase_six_pipeline_reuses_injected_resources(tmp_path, monkeypatch):
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    blank = np.full_like(image, 255)
    frames = (SampledFrame(image, 0, 0.0), SampledFrame(blank, 1, 1.0))
    sampler = Mock(return_value=VideoSample(frames, METADATA))
    monkeypatch.setattr(video_pipeline, "sample_video_frames", sampler)
    detector = Mock()
    detector.detect.side_effect = lambda rgb: () if rgb[0, 0, 0] else (FaceDetection((1, 1, 5, 5), 1.0),)
    classifier = Mock()
    classifier.classify.side_effect = [ClassificationResult(0.4, 0.6), ClassificationResult(0.8, 0.2)]
    pipeline = VideoDetectionPipeline(detector, classifier)
    entries = [entry("z"), entry("a")]
    manifest = load_manifest(write_manifest(tmp_path, entries), tmp_path)
    report = evaluate(manifest, pipeline, model=MODEL, data_kind="controlled_synthetic", num_frames=2)
    assert [row["prediction"] for row in report["results"]] == ["Fake", "Real"]
    assert [row["detection_coverage"] for row in report["results"]] == [0.5, 0.5]
    assert sampler.call_count == classifier.classify.call_count == 2
    assert detector.detect.call_count == 4
    assert all(call.args[1] == 2 for call in sampler.call_args_list)


def test_serialization_stable_with_fixed_clock_and_inputs(tmp_path):
    entries = [entry("z", dataset="controlled-é", label="Fake"), entry("a", split="validation")]
    scores = [result(0.7), result()]
    report, _ = run(tmp_path, entries, scores)
    repeated, _ = run(tmp_path, entries, scores)
    encoded = serialize_report(report)
    assert encoded == serialize_report(repeated)
    assert json.loads(encoded) == report
    assert encoded.endswith("\n") and "controlled-é" in encoded
    assert report["model"]["identifier"] == "controlled-test-double"
    assert report["configuration"]["data_kind"] == "controlled_synthetic"
    assert report["timing"]["evaluation_seconds"] == 5.0
    assert report["dataset_splits"] == [
        {"dataset": "controlled-é", "split": "test"},
        {"dataset": "synthetic-fixture", "split": "validation"},
    ]
    assert str(tmp_path) not in encoded
    with pytest.raises(ValueError):
        serialize_report({"invalid": float("nan")})


def test_cli_writes_report_and_initializes_each_adapter_once(tmp_path, monkeypatch):
    artifact = tmp_path / "fake-yunet.onnx"
    weights = b"controlled placeholder"
    artifact.write_bytes(weights)
    monkeypatch.setattr(evaluate_benchmark, "SIZE", len(weights))
    monkeypatch.setattr(evaluate_benchmark, "SHA256", hashlib.sha256(weights).hexdigest())
    monkeypatch.setattr(evaluate_benchmark, "MODEL_ID", MODEL.identifier)
    monkeypatch.setattr(evaluate_benchmark, "MODEL_REVISION", None)
    image = np.zeros((6, 6, 3), dtype=np.uint8)
    monkeypatch.setattr(video_pipeline, "sample_video_frames", Mock(return_value=VideoSample(
        (SampledFrame(image, 0, 0.0),), METADATA,
    )))
    init_detector = Mock()
    init_detector.return_value.detect.return_value = (FaceDetection((1, 1, 5, 5), 1.0),)
    init_classifier = Mock()
    init_classifier.return_value.classify.return_value = ClassificationResult(0.5, 0.5)
    monkeypatch.setattr(evaluate_benchmark, "FaceDetector", init_detector)
    monkeypatch.setattr(evaluate_benchmark, "FaceClassifier", init_classifier)
    manifest = write_manifest(tmp_path, [entry("z"), entry("a")])
    output = tmp_path / "report.json"
    evaluate_benchmark.main([
        str(manifest), str(tmp_path), str(output), "--data-kind", "controlled_synthetic",
        "--frames", "1", "--yunet", str(artifact), "--artifacts", str(tmp_path),
    ])
    report = json.loads(output.read_bytes())
    assert report["model"]["identifier"] == MODEL.identifier
    assert report["model"]["detector_sha256"] == hashlib.sha256(weights).hexdigest()
    assert report["configuration"]["requested_frames"] == 1
    assert [row["prediction"] for row in report["results"]] == ["Fake", "Fake"]
    init_detector.assert_called_once_with(artifact)
    init_classifier.assert_called_once_with(tmp_path)
    assert init_detector.return_value.detect.call_count == 2
    assert init_classifier.return_value.classify.call_count == 2


@pytest.mark.parametrize("case", ["bad-manifest", "bad-frames", "existing-output", "missing-parent"])
def test_cli_rejects_invalid_arguments_without_loading_models(tmp_path, monkeypatch, case):
    path = write_manifest(tmp_path, [] if case == "bad-manifest" else [entry()])
    output = tmp_path / "report.json"
    if case == "existing-output":
        output.write_text("protected", encoding="utf-8")
    if case == "missing-parent":
        output = tmp_path / "absent" / output.name
    loader = Mock()
    monkeypatch.setattr(evaluate_benchmark, "_load_pipeline", loader)
    arguments = [str(path), str(tmp_path), str(output), "--data-kind", "benchmark"]
    if case == "bad-frames":
        arguments += ["--frames", "0"]
    with pytest.raises(SystemExit) as exc:
        evaluate_benchmark.main(arguments)
    assert exc.value.code == 2
    loader.assert_not_called()
    if case == "existing-output":
        assert output.read_text(encoding="utf-8") == "protected"
    else:
        assert not output.exists()


def test_cli_bad_yunet_artifact_propagates_without_report(tmp_path, monkeypatch):
    path = write_manifest(tmp_path, [entry()])
    artifact = tmp_path / "fake-yunet.onnx"
    artifact.write_bytes(b"wrong")
    init_detector = Mock()
    monkeypatch.setattr(evaluate_benchmark, "FaceDetector", init_detector)
    output = tmp_path / "report.json"
    with pytest.raises(ArtifactError, match="YuNet weights"):
        evaluate_benchmark.main([
            str(path), str(tmp_path), str(output), "--data-kind", "benchmark",
            "--yunet", str(artifact),
        ])
    init_detector.assert_not_called()
    assert not output.exists()


def test_cli_model_initialization_failure_propagates_without_report(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path, [entry()])
    output = tmp_path / "report.json"
    loader = Mock(side_effect=ArtifactError("missing classifier artifact"))
    monkeypatch.setattr(evaluate_benchmark, "_load_pipeline", loader)
    with pytest.raises(ArtifactError, match="missing classifier artifact"):
        evaluate_benchmark.main([str(manifest), str(tmp_path), str(output), "--data-kind", "benchmark"])
    assert not output.exists()
