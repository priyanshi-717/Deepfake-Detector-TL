from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video_utils import compute_sample_indices, read_video_metadata, sample_video_frames


def _write_test_video(path: Path, frame_count: int = 30, fps: float = 15.0) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(frame_count):
            frame = np.full((120, 160, 3), fill_value=(i * 7) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_compute_sample_indices_spacing() -> None:
    assert compute_sample_indices(10, 4) == [0, 3, 6, 9]
    assert compute_sample_indices(3, 10) == [0, 1, 2]
    assert compute_sample_indices(0, 5) == []
    with pytest.raises(ValueError):
        compute_sample_indices(10, 0)


def test_sample_video_frames_reads_synthetic_mp4(tmp_path: Path) -> None:
    video_path = tmp_path / "sample.mp4"
    _write_test_video(video_path, frame_count=24, fps=12.0)

    metadata = read_video_metadata(video_path)
    assert metadata.total_frames == 24
    assert metadata.width == 160
    assert metadata.height == 120

    _, sampled = sample_video_frames(video_path, num_frames=6)
    assert len(sampled) == 6
    assert sampled[0].frame_index == 0
    assert sampled[-1].frame_index == 23
    assert sampled[0].image.size == (160, 120)


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Could not open video"):
        read_video_metadata(tmp_path / "does_not_exist.mp4")
