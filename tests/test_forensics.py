from __future__ import annotations

import numpy as np
from PIL import Image

from src.forensics import analyze_face_forensics


def test_forensics_report_fields_and_bounds() -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(160, 160, 3), dtype=np.uint8)
    report = analyze_face_forensics(Image.fromarray(arr))

    assert 0.0 <= report.high_freq_ratio <= 1.0
    assert report.center_sharpness >= 0.0
    assert report.border_sharpness >= 0.0
    assert report.boundary_sharpness_ratio >= 0.0
    assert report.noise_residual_std >= 0.0
    assert report.spectrum_image.size == (224, 224)
    assert report.spectrum_image.mode == "RGB"
