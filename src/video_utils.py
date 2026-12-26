"""Video frame extraction and uniform temporal sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from an input video file."""

    path: str
    fps: float
    total_frames: int
    duration_seconds: float
    width: int
    height: int


@dataclass(frozen=True)
class SampledFrame:
    """Single video frame sampled at a specific frame index and timestamp."""

    frame_index: int
    timestamp_seconds: float
    image: Image.Image


def compute_sample_indices(total_frames: int, num_frames: int) -> list[int]:
    """Select evenly spaced frame indices across a video."""
    if total_frames <= 0:
        return []
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    count = min(total_frames, num_frames)
    if count == 1:
        return [0]
    indices = np.linspace(0, total_frames - 1, num=count, dtype=int).tolist()
    return sorted(set(indices))


def _extract_metadata(cap: cv2.VideoCapture, path_str: str) -> VideoMetadata:
    """Extract sanitized metadata from an already-opened VideoCapture."""
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 0.0

    raw_total = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    total_frames = int(raw_total) if (math.isfinite(raw_total) and raw_total > 0.0) else 0

    raw_w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)
    width = int(raw_w) if (math.isfinite(raw_w) and raw_w > 0.0) else 0

    raw_h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)
    height = int(raw_h) if (math.isfinite(raw_h) and raw_h > 0.0) else 0

    effective_fps = fps if fps > 0.0 else 25.0
    duration = total_frames / effective_fps if total_frames > 0 else 0.0
    return VideoMetadata(
        path=path_str,
        fps=round(fps, 3),
        total_frames=total_frames,
        duration_seconds=round(duration, 3),
        width=width,
        height=height,
    )


def read_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read frame rate, frame count, and resolution from a video file."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path_str}")
    try:
        return _extract_metadata(cap, path_str)
    finally:
        cap.release()


def sample_video_frames(
    video_path: str | Path,
    num_frames: int = 16,
    max_duration_seconds: float | None = None,
) -> tuple[VideoMetadata, list[SampledFrame]]:
    """Extract evenly spaced RGB frames from a video file using a single capture."""
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")

    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path_str}")

    sampled: list[SampledFrame] = []
    try:
        metadata = _extract_metadata(cap, path_str)
        effective_fps = (
            metadata.fps if (math.isfinite(metadata.fps) and metadata.fps > 0.0) else 25.0
        )
        usable_frames = metadata.total_frames
        if max_duration_seconds is not None and max_duration_seconds > 0 and usable_frames > 0:
            usable_frames = min(usable_frames, max(1, int(max_duration_seconds * effective_fps)))

        if usable_frames > 0:
            target_indices = compute_sample_indices(usable_frames, num_frames)
            target_set = set(target_indices)
            max_target = target_indices[-1]
            idx = 0
            # Sequential grab avoids inaccurate seek jumps on variable-FPS MP4s while
            # decoding only the selected frames via retrieve().
            while idx <= max_target:
                if not cap.grab():
                    break
                if idx in target_set:
                    ok_ret, frame_bgr = cap.retrieve()
                    if not ok_ret or frame_bgr is None:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    sampled.append(
                        SampledFrame(
                            frame_index=idx,
                            timestamp_seconds=round(idx / effective_fps, 3),
                            image=Image.fromarray(rgb),
                        )
                    )
                idx += 1
        else:
            # Unknown frame count (e.g. WebM): maintain a bounded stride-decimated buffer
            # so RAM usage stays small regardless of clip length.
            max_raw = (
                max(1, int(max_duration_seconds * effective_fps))
                if (max_duration_seconds is not None and max_duration_seconds > 0)
                else 3000
            )
            buffer_limit = max(num_frames * 4, 32)
            stride = 1
            kept: list[tuple[int, Image.Image]] = []
            idx = 0
            while idx < max_raw:
                if not cap.grab():
                    break
                if idx % stride == 0:
                    ok_ret, frame_bgr = cap.retrieve()
                    if not ok_ret or frame_bgr is None:
                        break
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    kept.append((idx, Image.fromarray(rgb)))
                    if len(kept) > buffer_limit:
                        kept = kept[::2]
                        stride *= 2
                idx += 1

            observed_frames = idx + 1 if (idx == max_raw and cap.grab()) else idx
            if observed_frames > 0:
                metadata = VideoMetadata(
                    path=metadata.path,
                    fps=metadata.fps,
                    total_frames=observed_frames,
                    duration_seconds=round(observed_frames / effective_fps, 3),
                    width=metadata.width,
                    height=metadata.height,
                )

            for chosen_pos in compute_sample_indices(len(kept), num_frames):
                frame_idx, pil_img = kept[chosen_pos]
                sampled.append(
                    SampledFrame(
                        frame_index=frame_idx,
                        timestamp_seconds=round(frame_idx / effective_fps, 3),
                        image=pil_img,
                    )
                )
    finally:
        cap.release()

    if not sampled:
        raise ValueError(f"No readable frames found in video: {path_str}")

    return metadata, sampled
