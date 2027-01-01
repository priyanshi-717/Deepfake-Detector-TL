from threading import Lock
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

import app
from src.classifier import ArtifactError, ClassificationResult, InferenceError, ModelLoadError
from src.image_pipeline import ImageDetectionPipeline
from src.preprocessing import FaceDetection, FaceDetectionError


def png(width=20, height=10, value=128):
    success, encoded = cv2.imencode(".png", np.full((height, width, 3), value, dtype=np.uint8))
    assert success
    return encoded.tobytes()


@pytest.fixture
def ui(monkeypatch):
    detector = Mock(spec=["detect"])
    detector.detect.return_value = (FaceDetection((2, 1, 8, 7), 0.95),)
    classifier = Mock(spec=["classify"])
    classifier.classify.return_value = ClassificationResult(real_score=0.2, fake_score=0.8)
    detector_factory = Mock(return_value=detector)
    classifier_factory = Mock(return_value=classifier)
    monkeypatch.setattr(app, "FaceDetector", detector_factory)
    monkeypatch.setattr(app, "FaceClassifier", classifier_factory)
    app.get_resources.clear()
    try:
        view = AppTest.from_string("from app import render_app\nrender_app()").run()
        yield view, detector, classifier, detector_factory, classifier_factory
    finally:
        app.get_resources.clear()


def upload(view, data=None):
    if data is None:
        data = png()
    view.file_uploader[0].set_value(("upload.png", data, "image/png")).run()
    assert not view.exception


def analyze(view):
    view.button[0].click().run()
    assert not view.exception


def test_valid_upload_shows_preview_and_one_face_only_after_click(ui):
    view, detector, classifier, build_detector, build_classifier = ui
    upload(view)
    assert len(view.get("image")) == 1
    build_detector.assert_not_called()
    build_classifier.assert_not_called()

    analyze(view)

    assert len(view.get("image")) == 2
    assert [metric.label for metric in view.metric] == ["Real score", "Fake score"]
    assert [metric.value for metric in view.metric] == ["0.2000", "0.8000"]
    assert any("Model prediction: Fake" in item.value for item in view.markdown)
    detector.detect.assert_called_once()
    classifier.classify.assert_called_once()
    build_detector.assert_called_once_with(max_faces=app.MAX_FACES)
    build_classifier.assert_called_once()


def test_zero_faces_has_no_prediction(ui):
    view, detector, classifier, *_ = ui
    detector.detect.return_value = ()
    upload(view)
    analyze(view)

    assert "No faces detected" in view.info[0].value
    assert not view.metric
    classifier.classify.assert_not_called()


def test_multiple_faces_and_explicit_tie(ui):
    view, detector, classifier, *_ = ui
    detector.detect.return_value += (FaceDetection((11, 1, 18, 8), 0.9),)
    classifier.classify.side_effect = [
        ClassificationResult(real_score=0.9, fake_score=0.1),
        ClassificationResult(real_score=0.5, fake_score=0.5),
    ]
    upload(view)
    analyze(view)

    assert len(view.get("image")) == 3
    labels = [item.value for item in view.markdown if "Model prediction:" in item.value]
    assert labels == ["Model prediction: Real", "Model prediction: Tie (equal scores)"]
    assert [metric.value for metric in view.metric] == ["0.9000", "0.1000", "0.5000", "0.5000"]


def test_jpeg_upload(ui):
    view, *_ = ui
    success, encoded = cv2.imencode(".jpg", np.zeros((10, 20, 3), dtype=np.uint8))
    assert success
    view.file_uploader[0].set_value(("upload.jpg", encoded.tobytes(), "image/jpeg")).run()
    assert not view.exception
    assert len(view.get("image")) == 1
    analyze(view)
    assert len(view.metric) == 2


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"invalid", "readable JPEG or PNG"),
        (png()[:45], "could not be decoded"),
        (b"x" * (app.MAX_UPLOAD_MIB * 1024**2 + 1), "up to 4 MiB"),
        (png(width=2049), "2,048 pixels"),
        (png(width=1500, height=1500), "2 megapixels"),
    ],
    ids=["invalid-format", "truncated-image", "encoded-limit", "side-limit", "pixel-limit"],
)
def test_invalid_upload_never_initializes_models(ui, data, message):
    view, _, _, build_detector, build_classifier = ui
    upload(view, data)
    assert message in view.error[0].value
    assert not view.button
    build_detector.assert_not_called()
    build_classifier.assert_not_called()


def test_decoded_dimensions_are_checked_independently_of_the_header(ui, monkeypatch):
    view, _, _, build_detector, build_classifier = ui
    monkeypatch.setattr(
        app, "decode_image", lambda encoded: np.zeros((10, app.MAX_IMAGE_SIDE + 1, 3), dtype=np.uint8)
    )
    upload(view)

    assert "2,048 pixels" in view.error[0].value
    assert not view.button
    build_detector.assert_not_called()
    build_classifier.assert_not_called()


@pytest.mark.parametrize("error", [FileNotFoundError, ArtifactError, ModelLoadError])
def test_setup_errors_are_displayed(ui, error):
    view, _, _, build_detector, build_classifier = ui
    factory = build_detector if error is FileNotFoundError else build_classifier
    factory.side_effect = error("private path or internal detail")
    upload(view)
    analyze(view)

    assert view.error and "local" in view.error[0].value
    assert "private path" not in view.error[0].value
    assert not view.metric


@pytest.mark.parametrize("error", [FaceDetectionError, InferenceError])
def test_failed_reanalysis_clears_previous_result(ui, error):
    view, detector, classifier, *_ = ui
    upload(view)
    analyze(view)
    assert view.metric
    dependency = detector.detect if error is FaceDetectionError else classifier.classify
    dependency.side_effect = error("failed")

    analyze(view)
    assert "No predictions" in view.error[0].value
    assert not view.metric
    view.run()
    assert not view.metric


def test_upload_change_clears_scores_and_reuses_models(ui):
    view, detector, classifier, build_detector, build_classifier = ui
    upload(view)
    analyze(view)
    view.run()
    assert view.metric
    detector.detect.assert_called_once()

    upload(view, png(value=64))
    assert not view.metric
    analyze(view)

    build_detector.assert_called_once()
    build_classifier.assert_called_once()
    assert detector.detect.call_count == classifier.classify.call_count == 2


def test_injected_pipeline_runs_under_supplied_lock(monkeypatch):
    lock = Lock()
    detector = Mock(spec=["detect"])
    classifier = Mock(spec=["classify"])
    pipeline = ImageDetectionPipeline(detector, classifier)

    def detect(image):
        assert lock.locked()
        return ()

    detector.detect.side_effect = detect
    resources = Mock(return_value=(pipeline, lock))
    monkeypatch.setattr(app, "test_resources", resources, raising=False)
    view = AppTest.from_string(
        "from app import render_app, test_resources\nrender_app(test_resources)"
    ).run()
    upload(view)
    resources.assert_not_called()
    analyze(view)
    resources.assert_called_once()
    detector.detect.assert_called_once()
    assert not lock.locked()
    assert view.info
