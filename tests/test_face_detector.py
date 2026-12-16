from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.preprocessing import FaceDetectionError, FaceDetector


class Backend:
    rows = None

    def setInputSize(self, size):
        self.size = size

    def detect(self, image):
        self.image = image
        return 1, self.rows


@pytest.fixture
def detector_backend(monkeypatch, tmp_path):
    model = tmp_path / "model.onnx"
    model.touch()
    backend = Backend()
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *args: backend))
    return model, backend


def row(x=1, y=2, width=3, height=4, score=0.9):
    return [x, y, width, height, *([0] * 10), score]


@pytest.mark.parametrize("image,error", [
    ([], TypeError),
    (np.zeros((4, 4), np.uint8), ValueError),
    (np.zeros((4, 4, 4), np.uint8), ValueError),
    (np.zeros((4, 4, 3), np.float32), ValueError),
    (np.zeros((4, 0, 3), np.uint8), ValueError),
    (np.zeros((1, 12001, 3), np.uint8), ValueError),
])
def test_invalid_image(detector_backend, image, error):
    model, _ = detector_backend
    with pytest.raises(error):
        FaceDetector(model).detect(image)


@pytest.mark.parametrize("config", [
    {"score_threshold": float("nan")}, {"score_threshold": True},
    {"nms_threshold": 1.1}, {"max_input_side": 0}, {"max_faces": 2.5},
])
def test_invalid_configuration(detector_backend, config):
    model, _ = detector_backend
    with pytest.raises(ValueError):
        FaceDetector(model, **config)


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="setup_yunet"):
        FaceDetector(tmp_path / "missing.onnx")


def test_model_load_failure(tmp_path):
    model = tmp_path / "bad.onnx"
    model.write_bytes(b"invalid")
    with pytest.raises(FaceDetectionError, match="load"):
        FaceDetector(model)


def test_color_size_and_mapping(detector_backend):
    model, backend = detector_backend
    image = np.full((7, 11, 3), [20, 30, 40], dtype=np.uint8)
    backend.rows = np.array([row(1, 1, 2, 2)], np.float32)
    (detection,) = FaceDetector(model, max_input_side=5).detect(image)
    assert backend.size == (5, 3)
    assert backend.image.shape == (3, 5, 3)
    assert backend.image[0, 0].tolist() == [40, 30, 20]
    assert detection.box == (2, 2, 7, 7)
    assert detection.score == pytest.approx(0.9)


def test_multiple_filtering_clipping_and_order(detector_backend):
    model, backend = detector_backend
    backend.rows = np.array([
        row(6, 5, 9, 9, 0.91), row(-2, -1, 5, 3, 0.91), row(score=0.85),
        row(score=0.84), row(width=0), row(x=20), row(height=-1),
    ], np.float32)
    image = np.zeros((8, 9, 3), np.uint8)
    assert [d.box for d in FaceDetector(model).detect(image)] == [
        (0, 0, 3, 2), (6, 5, 9, 8), (1, 2, 4, 6),
    ]
    assert len(FaceDetector(model, max_faces=2).detect(image)) == 2
    assert backend.size == (9, 8)


@pytest.mark.parametrize("rows", [None, np.empty((0, 15))])
def test_no_faces(detector_backend, rows):
    model, backend = detector_backend
    backend.rows = rows
    assert FaceDetector(model).detect(np.zeros((8, 9, 3), np.uint8)) == ()


@pytest.mark.parametrize("rows", [
    [[0] * 15], np.zeros(15), np.zeros((1, 14)), np.full((1, 15), "x"),
    np.array([row(x=float("nan"))]), np.array([row(score=float("inf"))]),
    np.array([row(score=1.1)]),
])
def test_malformed_backend_output(detector_backend, rows):
    model, backend = detector_backend
    backend.rows = rows
    with pytest.raises(FaceDetectionError):
        FaceDetector(model).detect(np.zeros((8, 9, 3), np.uint8))


def test_backend_failures(detector_backend, monkeypatch):
    model, backend = detector_backend
    detector = FaceDetector(model)
    image = np.zeros((8, 9, 3), np.uint8)
    monkeypatch.setattr(backend, "detect", lambda image: (0, None))
    with pytest.raises(FaceDetectionError, match="status"):
        detector.detect(image)

    def fail(image):
        raise cv2.error("test inference error")

    monkeypatch.setattr(backend, "detect", fail)
    with pytest.raises(FaceDetectionError, match="inference failed"):
        detector.detect(image)
