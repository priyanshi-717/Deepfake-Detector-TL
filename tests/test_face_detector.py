from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
import urllib.error

import cv2
import numpy as np
from PIL import Image
import pytest

from src.face_detector import (
    FaceBox,
    FaceExtractor,
    draw_face_annotations,
    expand_and_clamp_box,
    open_rgb_image,
)


def test_expand_and_clamp_box_respects_bounds() -> None:
    box = FaceBox(x1=10, y1=15, x2=110, y2=115, confidence=0.95)
    expanded = expand_and_clamp_box(box, image_width=120, image_height=130, margin_ratio=0.2)
    assert expanded.x1 == 0
    assert expanded.y1 == 0
    assert expanded.x2 == 120
    assert expanded.y2 == 130


def test_draw_face_annotations_preserves_dimensions_and_clamps_right_edge() -> None:
    img = Image.new("RGB", (240, 180), color=(120, 140, 160))
    box = FaceBox(x1=200, y1=30, x2=238, y2=130, confidence=0.9)
    annotated = draw_face_annotations(img, [(box, "Face 1: Fake (88.0% fake)", (220, 38, 38))])
    assert annotated.size == (240, 180)
    assert np.any(np.asarray(annotated) != np.asarray(img))


def test_invalid_backend_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported face detection backend"):
        FaceExtractor(backend="invalid_backend")


def test_haar_detector_returns_empty_on_blank_image() -> None:
    blank = Image.new("RGB", (200, 200), color=(255, 255, 255))
    extractor = FaceExtractor(backend="haar")
    assert extractor.detect_faces(blank) == []


def test_haar_detector_returns_cropped_face_deterministically() -> None:
    class _StubCascade:
        def detectMultiScale(self, *args, **kwargs):
            return np.array([[60, 50, 100, 100]], dtype=int)

    canvas = np.full((240, 240, 3), 220, dtype=np.uint8)
    extractor = FaceExtractor(backend="haar", min_face_size=24, margin_ratio=0.2)
    extractor._haar_cascade = _StubCascade()

    faces = extractor.detect_faces(Image.fromarray(canvas))
    assert len(faces) == 1
    assert faces[0].box == FaceBox(x1=60, y1=50, x2=160, y2=150, confidence=0.85)
    assert faces[0].padded_box == FaceBox(x1=40, y1=30, x2=180, y2=170, confidence=0.85)
    assert faces[0].crop.size == (140, 140)
    assert faces[0].backend == "haar"


def test_mediapipe_negative_origin_clamping_tasks_and_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mp = SimpleNamespace(
        Image=lambda image_format, data: data,
        ImageFormat=SimpleNamespace(SRGB="SRGB"),
    )
    monkeypatch.setitem(__import__("sys").modules, "mediapipe", fake_mp)

    class _FakeTasksDetector:
        def __init__(self) -> None:
            self.closed = False

        def detect(self, mp_image):
            det = SimpleNamespace(
                bounding_box=SimpleNamespace(origin_x=-20, origin_y=-10, width=100, height=90),
                categories=[SimpleNamespace(score=0.92)],
            )
            return SimpleNamespace(detections=[det])

        def close(self) -> None:
            self.closed = True

    extractor = FaceExtractor(backend="mediapipe", min_face_size=32, margin_ratio=0.0)
    tasks_det = _FakeTasksDetector()
    extractor._mp_tasks_detector = tasks_det
    extractor._mp_init_attempted = True

    rgb = np.zeros((200, 200, 3), dtype=np.uint8)
    boxes = extractor._detect_with_mediapipe(rgb)
    assert len(boxes) == 1
    assert boxes[0] == FaceBox(x1=0, y1=0, x2=80, y2=80, confidence=0.92)

    extractor.close()
    assert tasks_det.closed is True
    assert extractor._mp_tasks_detector is None
    assert extractor._mp_init_attempted is False

    class _FakeLegacyDetector:
        def process(self, rgb_img):
            rel = SimpleNamespace(xmin=-0.1, ymin=-0.05, width=0.5, height=0.45)
            det = SimpleNamespace(
                location_data=SimpleNamespace(relative_bounding_box=rel),
                score=[0.88],
            )
            return SimpleNamespace(detections=[det])

    extractor._mp_legacy_detector = _FakeLegacyDetector()
    extractor._mp_init_attempted = True
    legacy_boxes = extractor._detect_with_mediapipe(rgb)
    assert len(legacy_boxes) == 1
    assert legacy_boxes[0] == FaceBox(x1=0, y1=0, x2=80, y2=80, confidence=0.88)


def test_open_rgb_image_applies_exif_transpose(tmp_path: Path) -> None:
    raw = Image.new("RGB", (60, 30), color=(40, 90, 140))
    exif = Image.Exif()
    exif[274] = 6  # Orientation: 90 degrees CW rotation required to display upright
    img_path = tmp_path / "rotated.jpg"
    raw.save(img_path, format="JPEG", exif=exif)

    opened = open_rgb_image(img_path)
    assert opened.mode == "RGB"
    assert opened.size == (30, 60)


def test_mediapipe_model_download_atomic_and_error_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    extractor = FaceExtractor(backend="mediapipe", cache_dir=tmp_path)

    def _fail_urlopen(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)
    assert extractor._resolve_mediapipe_model() is None
    assert extractor._mp_last_error is not None
    assert extractor._mp_init_attempted is False

    payload = b"tflite-model-bytes"
    monkeypatch.setattr("urllib.request.urlopen", lambda *args, **kwargs: io.BytesIO(payload))
    model_path = extractor._resolve_mediapipe_model()
    assert model_path is not None
    assert model_path.read_bytes() == payload
