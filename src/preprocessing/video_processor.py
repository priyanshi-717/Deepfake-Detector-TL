"""Bounded local-video decoding and deterministic RGB frame sampling."""

from __future__ import annotations

import math
from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

RGBImage = NDArray[np.uint8]

MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = 60.0
MAX_SAMPLE_COUNT = 32
MAX_VIDEO_DIMENSION = 1920
MAX_VIDEO_PIXELS = 2_073_600
MAX_DECODED_FRAMES = 3_600
DEFAULT_SAMPLE_COUNT = 16


class VideoProcessingError(ValueError):
    """Raised when video input, metadata, or decoding violates policy."""


@dataclass(frozen=True)
class SampledFrame:
    """One decoded frame in canonical RGB format."""

    image: RGBImage
    frame_index: int
    timestamp_seconds: float


@dataclass(frozen=True)
class VideoMetadata:
    """Backend-reported properties plus the number of frames returned.

    Reported values come from OpenCV and are not independently verified as
    true source properties. ``estimated_duration_seconds`` is frame_count / fps
    and assumes constant frame rate. Timestamps use frame_index / fps under the
    same assumption; variable-frame-rate timing is not represented.
    """

    reported_frame_count: int
    reported_fps: float
    reported_width: int
    reported_height: int
    estimated_duration_seconds: float
    actual_sampled_frame_count: int


@dataclass(frozen=True)
class VideoSample:
    """Frames and OpenCV-reported metadata for one input video."""

    frames: tuple[SampledFrame, ...]
    metadata: VideoMetadata


def select_frame_indices(frame_count: int, num_frames: int = DEFAULT_SAMPLE_COUNT) -> tuple[int, ...]:
    """Return unique uniform indices, including endpoints when possible.

    A single requested frame uses the floor midpoint. Otherwise indices are
    rounded from an evenly spaced grid over [0, frame_count - 1].
    """
    if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count <= 0:
        raise ValueError("frame_count must be a positive integer")
    _validate_sample_count(num_frames)
    count = min(frame_count, num_frames)
    if count == 1:
        return ((frame_count - 1) // 2,)
    return tuple((i * (frame_count - 1) + (count - 1) // 2) // (count - 1) for i in range(count))


def _validate_sample_count(num_frames: int) -> None:
    if isinstance(num_frames, bool) or not isinstance(num_frames, int):
        raise TypeError("num_frames must be an integer")
    if num_frames <= 0 or num_frames > MAX_SAMPLE_COUNT:
        raise ValueError(f"num_frames must be between 1 and {MAX_SAMPLE_COUNT}")


def _check_signature(path: Path, extension: str) -> None:
    try:
        with path.open("rb") as stream:
            header = stream.read(12)
    except OSError as exc:
        raise VideoProcessingError(f"Cannot read video file: {path}") from exc
    is_avi = len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    is_mp4 = len(header) >= 8 and header[4:8] == b"ftyp"
    if not ((extension == ".avi" and is_avi) or (extension == ".mp4" and is_mp4)):
        raise VideoProcessingError("Video signature does not match the supported MP4/AVI policy")


def _validate_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise VideoProcessingError("Video dimensions must be positive")
    if max(width, height) > MAX_VIDEO_DIMENSION or width * height > MAX_VIDEO_PIXELS:
        raise VideoProcessingError("Video frame dimensions exceed configured limits")


def sample_video_frames(
    path: str | PathLike[str], num_frames: int = DEFAULT_SAMPLE_COUNT
) -> VideoSample:
    """Sample a local MP4 or AVI as ordered RGB uint8 frames.

    The input is size limited and OpenCV must report finite positive FPS,
    frame count and dimensions. The decoder reads sequentially only as far as
    the last target index and never retains unselected frames. This bounds the
    work to at most ``MAX_DECODED_FRAMES`` reads but does not validate unseen
    trailing data or protect against native decoder allocation, vulnerabilities,
    or hangs. OpenCV codec support depends on the installed backend.
    """
    _validate_sample_count(num_frames)
    try:
        video_path = Path(path)
    except (TypeError, ValueError) as exc:
        raise TypeError("path must be a filesystem path") from exc
    try:
        stat = video_path.stat()
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise VideoProcessingError(f"Cannot access video path: {video_path}") from exc
    if not video_path.is_file():
        raise VideoProcessingError("Video path must be a regular file")
    if stat.st_size == 0:
        raise VideoProcessingError("Video file is empty")
    if stat.st_size > MAX_VIDEO_BYTES:
        raise VideoProcessingError(f"Video exceeds the {MAX_VIDEO_BYTES}-byte size limit")
    extension = video_path.suffix.lower()
    if extension not in (".mp4", ".avi"):
        raise VideoProcessingError("Only .mp4 and .avi files are supported")
    _check_signature(video_path, extension)

    try:
        capture = cv2.VideoCapture(str(video_path))
    except cv2.error as exc:
        raise VideoProcessingError("OpenCV could not initialize the video decoder") from exc
    try:
        if not capture.isOpened():
            raise VideoProcessingError("OpenCV could not open the video")
        raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
        raw_count = float(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(raw_fps) or raw_fps <= 0:
            raise VideoProcessingError("Video FPS metadata is invalid or unavailable")
        if not math.isfinite(raw_count) or raw_count <= 0 or not raw_count.is_integer():
            raise VideoProcessingError("Video frame-count metadata is invalid or unavailable")
        if not math.isfinite(raw_width) or not raw_width.is_integer() or not math.isfinite(raw_height) or not raw_height.is_integer():
            raise VideoProcessingError("Video dimension metadata is invalid or unavailable")
        frame_count, width, height = int(raw_count), int(raw_width), int(raw_height)
        _validate_dimensions(width, height)
        duration = frame_count / raw_fps
        if not math.isfinite(duration) or duration > MAX_VIDEO_DURATION_SECONDS:
            raise VideoProcessingError("Reported video duration exceeds the configured limit")
        indices = select_frame_indices(frame_count, num_frames)
        if indices[-1] >= MAX_DECODED_FRAMES:
            raise VideoProcessingError("Requested samples exceed the sequential decode work budget")
        targets = set(indices)
        sampled: list[SampledFrame] = []
        for index in range(indices[-1] + 1):
            ok, bgr = capture.read()
            if not ok or bgr is None or bgr.size == 0:
                if index in targets:
                    raise VideoProcessingError(f"Video decoding ended before requested frame {index}")
                raise VideoProcessingError(f"Video decoding failed at frame {index}")
            if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
                raise VideoProcessingError(f"Decoded frame {index} is not a three-channel uint8 image")
            actual_height, actual_width = bgr.shape[:2]
            _validate_dimensions(actual_width, actual_height)
            if (actual_width, actual_height) != (width, height):
                raise VideoProcessingError(f"Decoded frame {index} dimensions disagree with reported metadata")
            if index in targets:
                try:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                except cv2.error as exc:
                    raise VideoProcessingError(f"Could not convert frame {index} to RGB") from exc
                sampled.append(SampledFrame(rgb, index, index / raw_fps))
        if len(sampled) != len(indices):
            raise VideoProcessingError("Decoder returned an incomplete sample set")
        metadata = VideoMetadata(frame_count, raw_fps, width, height, duration, len(sampled))
        return VideoSample(tuple(sampled), metadata)
    except cv2.error as exc:
        raise VideoProcessingError("OpenCV failed while processing video") from exc
    finally:
        capture.release()
