"""Video frame extraction and uniform temporal sampling utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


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


def read_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read frame rate, frame count, and resolution from a video file."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path_str}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()

    effective_fps = fps if fps > 0 else 25.0
    duration = total_frames / effective_fps if total_frames > 0 else 0.0
    return VideoMetadata(
        path=path_str,
        fps=round(fps, 3),
        total_frames=total_frames,
        duration_seconds=round(duration, 3),
        width=width,
        height=height,
    )


def sample_video_frames(
    video_path: str | Path,
    num_frames: int = 16,
    max_duration_seconds: float | None = None,
) -> tuple[VideoMetadata, list[SampledFrame]]:
    """Extract evenly spaced RGB frames from a video file.

    Falls back to sequential decoding if random frame seeking fails or frame
    count metadata is missing.
    """
    metadata = read_video_metadata(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")

    effective_fps = metadata.fps if metadata.fps > 0 else 25.0
    usable_frames = metadata.total_frames
    if max_duration_seconds is not None and max_duration_seconds > 0 and usable_frames > 0:
        usable_frames = min(usable_frames, int(max_duration_seconds * effective_fps))

    sampled: list[SampledFrame] = []
    try:
        if usable_frames > 0:
            target_indices = compute_sample_indices(usable_frames, num_frames)
            target_set = set(target_indices)
            idx = 0
            # Sequential scan avoids inaccurate seek jumps on variable-FPS MP4s.
            max_target = target_indices[-1]
            while idx <= max_target:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if idx in target_set:
                    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    sampled.append(
                        SampledFrame(
                            frame_index=idx,
                            timestamp_seconds=round(idx / effective_fps, 2),
                            image=Image.fromarray(rgb),
                        )
                    )
                idx += 1
        else:
            raw_frames: list[tuple[int, np.ndarray]] = []
            idx = 0
            max_raw = int(max_duration_seconds * effective_fps) if max_duration_seconds else 3000
            while idx < max_raw:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                raw_frames.append((idx, frame_bgr))
                idx += 1
            for chosen_pos in compute_sample_indices(len(raw_frames), num_frames):
                frame_idx, frame_bgr = raw_frames[chosen_pos]
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                sampled.append(
                    SampledFrame(
                        frame_index=frame_idx,
                        timestamp_seconds=round(frame_idx / effective_fps, 2),
                        image=Image.fromarray(rgb),
                    )
                )
    finally:
        cap.release()

    if not sampled:
        raise ValueError(f"No readable frames found in video: {video_path}")

    return metadata, sampled
