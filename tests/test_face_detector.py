from __future__ import annotations

import cv2
import numpy as np
from PIL import Image
import pytest

from src.face_detector import FaceBox, FaceExtractor, draw_face_annotations, expand_and_clamp_box


def test_expand_and_clamp_box_respects_bounds() -> None:
    box = FaceBox(x1=10, y1=15, x2=110, y2=115, confidence=0.95)
    expanded = expand_and_clamp_box(box, image_width=120, image_height=130, margin_ratio=0.2)
    assert expanded.x1 == 0
    assert expanded.y1 == 0
    assert expanded.x2 == 120
    assert expanded.y2 == 130


def test_draw_face_annotations_preserves_dimensions() -> None:
    img = Image.new("RGB", (240, 180), color=(120, 140, 160))
    box = FaceBox(x1=40, y1=30, x2=140, y2=130, confidence=0.9)
    annotated = draw_face_annotations(img, [(box, "Fake (88.0%)", (220, 38, 38))])
    assert annotated.size == (240, 180)
    assert np.any(np.asarray(annotated) != np.asarray(img))


def test_invalid_backend_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported face detection backend"):
        FaceExtractor(backend="invalid_backend")


def test_haar_detector_returns_empty_on_blank_image() -> None:
    blank = Image.new("RGB", (200, 200), color=(255, 255, 255))
    extractor = FaceExtractor(backend="haar")
    assert extractor.detect_faces(blank) == []


def test_haar_detector_handles_synthetic_face_like_pattern() -> None:
    # Draw high-contrast symmetric eyes/nose/mouth oval to verify pipeline execution.
    canvas = np.full((240, 240, 3), 220, dtype=np.uint8)
    cv2.ellipse(canvas, (120, 120), (65, 85), 0, 0, 360, (170, 170, 170), -1)
    cv2.circle(canvas, (95, 95), 10, (30, 30, 30), -1)
    cv2.circle(canvas, (145, 95), 10, (30, 30, 30), -1)
    cv2.ellipse(canvas, (120, 150), (22, 8), 0, 0, 180, (50, 50, 50), 3)

    extractor = FaceExtractor(backend="haar", min_face_size=24)
    faces = extractor.detect_faces(Image.fromarray(canvas))
    for face in faces:
        assert face.crop.width >= 24
        assert face.crop.height >= 24
        assert face.backend == "haar"
