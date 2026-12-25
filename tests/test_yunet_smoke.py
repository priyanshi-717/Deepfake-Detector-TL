"""Optional offline checks using locally provisioned Phase 2 artifacts."""

from pathlib import Path

import numpy as np
import pytest

from src.preprocessing import DEFAULT_MODEL_PATH, FaceDetector, crop_faces, load_image

ASTRONAUT = Path(__file__).resolve().parents[1] / ".development/phase_02_fixtures/astronaut.png"


@pytest.fixture(scope="module")
def yunet():
    if not DEFAULT_MODEL_PATH.is_file():
        pytest.skip("Run scripts/setup_yunet.py to enable real YuNet smoke tests")
    return FaceDetector()


def test_yunet_blank_image(yunet):
    assert yunet.detect(np.zeros((64, 96, 3), dtype=np.uint8)) == ()


def test_yunet_public_domain_portrait(yunet):
    if not ASTRONAUT.is_file():
        pytest.skip("Local NASA astronaut image is absent (see the Phase 2 record)")
    image = load_image(ASTRONAUT)
    detections = yunet.detect(image)
    assert detections
    left, top, right, bottom = detections[0].box
    # The detected box must cover the center of the visible face.
    assert left <= 225 < right and top <= 110 < bottom
    assert crop_faces(image, detections)[0].image.dtype == np.uint8
