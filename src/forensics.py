"""Lightweight signal-level image forensics cues for explainability.

These metrics provide interpretable frequency and sharpness diagnostics alongside
neural classifier predictions. They are auxiliary indicators and should not be
treated as standalone verdicts because compression and blur also alter them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ForensicsReport:
    """Signal-level measurements computed on a face crop."""

    high_freq_ratio: float
    center_sharpness: float
    border_sharpness: float
    boundary_sharpness_ratio: float
    noise_residual_std: float
    spectrum_image: Image.Image


def _radial_fft_metrics(gray: np.ndarray) -> tuple[float, Image.Image]:
    """Compute high-frequency energy ratio and log-magnitude FFT visualization."""
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    window = np.outer(np.hanning(224), np.hanning(224)).astype(np.float32)
    centered = (resized - float(np.mean(resized))) * window

    fft_shift = np.fft.fftshift(np.fft.fft2(centered))
    magnitude = np.abs(fft_shift)
    log_mag = np.log1p(magnitude)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    max_r = float(min(cy, cx))
    high_mask = (radius >= 0.35 * max_r) & (radius <= max_r)
    total_mask = (radius >= 2.0) & (radius <= max_r)

    power = magnitude ** 2
    total_energy = float(np.sum(power[total_mask])) + 1e-8
    high_energy = float(np.sum(power[high_mask]))
    high_freq_ratio = high_energy / total_energy

    norm_spec = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(norm_spec, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return float(round(high_freq_ratio, 4)), Image.fromarray(colored_rgb)


def _boundary_sharpness_metrics(gray: np.ndarray) -> tuple[float, float, float]:
    """Compare Laplacian variance in the inner face region vs outer border."""
    resized = cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(resized, cv2.CV_64F)

    h, w = lap.shape
    y0, y1 = int(h * 0.2), int(h * 0.8)
    x0, x1 = int(w * 0.2), int(w * 0.8)

    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[y0:y1, x0:x1] = True

    center_var = float(np.var(lap[center_mask]))
    border_var = float(np.var(lap[~center_mask]))
    ratio = center_var / (border_var + 1e-6)
    return round(center_var, 2), round(border_var, 2), round(ratio, 3)


def _high_pass_noise_std(rgb: np.ndarray) -> float:
    """Estimate high-pass residual noise across RGB channels."""
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32)
    blurred = cv2.GaussianBlur(resized, (5, 5), 1.0)
    residual = resized - blurred
    return round(float(np.std(residual)), 3)


def analyze_face_forensics(face_image: Image.Image) -> ForensicsReport:
    """Compute frequency, boundary sharpness, and residual noise cues for a face crop."""
    rgb = np.asarray(face_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    high_freq_ratio, spectrum_image = _radial_fft_metrics(gray)
    center_sharpness, border_sharpness, boundary_ratio = _boundary_sharpness_metrics(gray)
    noise_std = _high_pass_noise_std(rgb)

    return ForensicsReport(
        high_freq_ratio=high_freq_ratio,
        center_sharpness=center_sharpness,
        border_sharpness=border_sharpness,
        boundary_sharpness_ratio=boundary_ratio,
        noise_residual_std=noise_std,
        spectrum_image=spectrum_image,
    )
