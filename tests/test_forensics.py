from __future__ import annotations

import numpy as np
from PIL import Image

from src.forensics import analyze_face_forensics


def test_forensics_report_fields_and_bounds() -> None:
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 255, size=(160, 140, 3), dtype=np.uint8)
    report = analyze_face_forensics(Image.fromarray(arr))

    assert 0.0 <= report.high_freq_ratio <= 1.0
    assert report.center_sharpness >= 0.0
    assert report.border_sharpness >= 0.0
    assert report.boundary_sharpness_ratio >= 0.0
    assert report.noise_residual_std >= 0.0
    assert report.spectrum_image.size == (224, 224)
    assert report.spectrum_image.mode == "RGB"
    assert report.crop_resolution == (140, 160)
    assert isinstance(report.interpretation_hint, str) and len(report.interpretation_hint) > 0


def test_forensics_handles_small_and_large_crops() -> None:
    small = Image.fromarray(np.full((80, 96, 3), 128, dtype=np.uint8))
    small_rep = analyze_face_forensics(small)
    assert small_rep.crop_resolution == (96, 80)
    assert "Low-resolution" in small_rep.interpretation_hint
    assert small_rep.spectrum_image.size == (224, 224)

    rng = np.random.default_rng(7)
    large_arr = rng.integers(0, 255, size=(520, 640, 3), dtype=np.uint8)
    large_rep = analyze_face_forensics(Image.fromarray(large_arr))
    assert large_rep.crop_resolution == (640, 520)
    assert large_rep.spectrum_image.size == (224, 224)
