"""Stage 1: Image loading and evenly spaced video frame sampling (OpenCV)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})
VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})


@dataclass(frozen=True)
class SampledFrame:
    """A single raw BGR frame extracted from an image or video."""

    frame_index: int
    timestamp_sec: float
    bgr_frame: np.ndarray


def load_image(image_path: str | Path) -> SampledFrame:
    """Load a single image file in BGR format."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image file not found: {path}")

    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"OpenCV could not decode image: {path}")

    return SampledFrame(frame_index=0, timestamp_sec=0.0, bgr_frame=frame)


def sample_video_frames(
    video_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int | None = None,
) -> list[SampledFrame]:
    """Sample evenly spaced frames from a video using OpenCV VideoCapture.

    Args:
        video_path: Path to the input video file.
        sample_fps: Desired sampling rate in frames per second (e.g., 1.0 = 1 frame/sec).
        max_frames: Optional hard cap on the number of frames returned.

    Returns:
        List of ``SampledFrame`` objects in chronological order.
    """
    if sample_fps <= 0:
        raise ValueError(f"sample_fps must be positive, got {sample_fps}")
    if max_frames is not None and max_frames <= 0:
        raise ValueError(f"max_frames must be positive when set, got {max_frames}")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open video: {path}")

    try:
        native_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(native_fps) or native_fps <= 0:
            # Fallback when container metadata omits FPS.
            native_fps = 30.0

        frame_step = max(1, int(round(native_fps / sample_fps)))
        sampled: list[SampledFrame] = []
        frame_index = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_index % frame_step == 0:
                timestamp_sec = frame_index / native_fps
                sampled.append(
                    SampledFrame(
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        bgr_frame=frame,
                    )
                )
                if max_frames is not None and len(sampled) >= max_frames:
                    break

            frame_index += 1

        return sampled
    finally:
        capture.release()


def load_media_frames(
    media_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int | None = None,
) -> list[SampledFrame]:
    """Load frames from either an image file or a video file based on extension."""
    path = Path(media_path)
    suffix = path.suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        return [load_image(path)]
    if suffix in VIDEO_EXTENSIONS:
        return sample_video_frames(path, sample_fps=sample_fps, max_frames=max_frames)

    supported = sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS)
    raise ValueError(
        f"Unsupported media extension '{suffix}' for {path}. "
        f"Supported extensions: {', '.join(supported)}"
    )
