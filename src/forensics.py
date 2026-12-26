"""Lightweight signal-level image forensics cues for explainability.

These measurements give frequency and sharpness context alongside neural
classifier outputs. They are auxiliary indicators because JPEG compression,
upscaling, and camera blur also affect them.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

_MAX_ANALYSIS_SIDE = 384
_SPECTRUM_DISPLAY_SIZE = (224, 224)


@dataclass(frozen=True)
class ForensicsReport:
    """Signal-level measurements computed on a face crop."""

    high_freq_ratio: float
    center_sharpness: float
    border_sharpness: float
    boundary_sharpness_ratio: float
    noise_residual_std: float
    spectrum_image: Image.Image
    crop_resolution: tuple[int, int] = (0, 0)
    interpretation_hint: str = ""


def _prepare_analysis_rgb(rgb: np.ndarray) -> np.ndarray:
    """Keep small crops at native size; downscale only if longest side exceeds 384px."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= _MAX_ANALYSIS_SIDE:
        return rgb
    scale = _MAX_ANALYSIS_SIDE / float(longest)
    new_w = max(8, int(round(w * scale)))
    new_h = max(8, int(round(h * scale)))
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _radial_fft_metrics(gray: np.ndarray) -> tuple[float, Image.Image]:
    """Compute high-frequency energy ratio and a 224x224 FFT spectrum preview."""
    h, w = gray.shape
    gray_f = gray.astype(np.float32)
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    centered = (gray_f - float(np.mean(gray_f))) * window

    fft_shift = np.fft.fftshift(np.fft.fft2(centered))
    magnitude = np.abs(fft_shift)
    log_mag = np.log1p(magnitude)

    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)

    max_r = float(max(2, min(cy, cx)))
    min_r = 2.0 if max_r >= 4.0 else 1.0
    high_mask = (radius >= 0.35 * max_r) & (radius <= max_r)
    total_mask = (radius >= min_r) & (radius <= max_r)

    power = magnitude ** 2
    total_energy = float(np.sum(power[total_mask])) + 1e-8
    high_energy = float(np.sum(power[high_mask]))
    high_freq_ratio = high_energy / total_energy

    norm_spec = cv2.normalize(log_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(norm_spec, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    if (w, h) != _SPECTRUM_DISPLAY_SIZE:
        colored_rgb = cv2.resize(colored_rgb, _SPECTRUM_DISPLAY_SIZE, interpolation=cv2.INTER_LINEAR)
    return float(round(high_freq_ratio, 4)), Image.fromarray(colored_rgb)


def _boundary_sharpness_metrics(gray: np.ndarray) -> tuple[float, float, float]:
    """Compare Laplacian variance in the inner face region vs outer border."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    h, w = lap.shape
    y0 = max(1, int(h * 0.2)) if h >= 5 else 0
    y1 = min(h - 1, int(h * 0.8)) if h >= 5 else h
    x0 = max(1, int(w * 0.2)) if w >= 5 else 0
    x1 = min(w - 1, int(w * 0.8)) if w >= 5 else w

    center_mask = np.zeros((h, w), dtype=bool)
    center_mask[y0:y1, x0:x1] = True
    if not np.any(~center_mask):
        var = float(np.var(lap))
        return round(var, 2), round(var, 2), 1.0

    center_var = float(np.var(lap[center_mask]))
    border_var = float(np.var(lap[~center_mask]))
    ratio = center_var / (border_var + 1e-6)
    return round(center_var, 2), round(border_var, 2), round(ratio, 3)


def _high_pass_noise_std(rgb: np.ndarray) -> float:
    """Estimate high-pass residual noise across RGB channels."""
    rgb_f = rgb.astype(np.float32)
    blurred = cv2.GaussianBlur(rgb_f, (5, 5), 1.0)
    residual = rgb_f - blurred
    return round(float(np.std(residual)), 3)


def _build_interpretation_hint(
    high_freq_ratio: float,
    boundary_ratio: float,
    noise_std: float,
    width: int,
    height: int,
) -> str:
    """Summarize what the forensics readings indicate in plain terms."""
    if min(width, height) < 112:
        return "Low-resolution crop; fine texture and frequency cues may be blurred."
    if boundary_ratio > 2.5 or boundary_ratio < 0.4:
        return "Center and border sharpness differ noticeably, which can reflect blending or shallow focus."
    if high_freq_ratio < 0.05 or noise_std < 1.5:
        return "Low high-frequency energy, typical of heavy smoothing or JPEG recompression."
    return "Frequency and sharpness cues sit in typical ranges; treat as an auxiliary check."


def analyze_face_forensics(face_image: Image.Image) -> ForensicsReport:
    """Compute frequency, boundary sharpness, and residual noise cues for a face crop."""
    rgb = np.asarray(face_image.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    analysis_rgb = _prepare_analysis_rgb(rgb)
    gray = cv2.cvtColor(analysis_rgb, cv2.COLOR_RGB2GRAY)

    high_freq_ratio, spectrum_image = _radial_fft_metrics(gray)
    center_sharpness, border_sharpness, boundary_ratio = _boundary_sharpness_metrics(gray)
    noise_std = _high_pass_noise_std(analysis_rgb)
    hint = _build_interpretation_hint(
        high_freq_ratio=high_freq_ratio,
        boundary_ratio=boundary_ratio,
        noise_std=noise_std,
        width=orig_w,
        height=orig_h,
    )

    return ForensicsReport(
        high_freq_ratio=high_freq_ratio,
        center_sharpness=center_sharpness,
        border_sharpness=border_sharpness,
        boundary_sharpness_ratio=boundary_ratio,
        noise_residual_std=noise_std,
        spectrum_image=spectrum_image,
        crop_resolution=(orig_w, orig_h),
        interpretation_hint=hint,
    )
