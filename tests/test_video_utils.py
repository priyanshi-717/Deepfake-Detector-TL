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


def test_sample_video_frames_max_duration_truncates(tmp_path: Path) -> None:
    video_path = tmp_path / "three_seconds.mp4"
    _write_test_video(video_path, frame_count=30, fps=10.0)

    metadata, sampled = sample_video_frames(video_path, num_frames=6, max_duration_seconds=1.5)
    assert metadata.duration_seconds == 3.0
    assert len(sampled) == 6
    assert sampled[-1].frame_index <= 14
    assert sampled[-1].timestamp_seconds <= 1.5


def test_sample_video_frames_unknown_frame_count_single_capture_and_nonfinite_fps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    open_calls = 0

    class _FakeWebmCapture:
        def __init__(self, path: str) -> None:
            nonlocal open_calls
            open_calls += 1
            self._pos = -1
            self._total = 80
            self.retrieved = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return float("nan")
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 0.0
            if prop == cv2.CAP_PROP_FRAME_WIDTH:
                return 64.0
            if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                return 48.0
            return 0.0

        def grab(self) -> bool:
            if self._pos + 1 >= self._total:
                return False
            self._pos += 1
            return True

        def retrieve(self):
            self.retrieved += 1
            frame = np.full((48, 64, 3), fill_value=self._pos % 255, dtype=np.uint8)
            return True, frame

        def release(self) -> None:
            pass

    monkeypatch.setattr("cv2.VideoCapture", _FakeWebmCapture)
    dummy = tmp_path / "unknown.webm"
    dummy.write_bytes(b"stub")

    metadata, sampled = sample_video_frames(dummy, num_frames=8)
    assert open_calls == 1
    assert metadata.fps == 0.0
    assert metadata.total_frames == 80
    assert len(sampled) == 8
    assert sampled[0].frame_index == 0
    assert sampled[-1].frame_index > 60
    # Fallback fps=25.0 -> frame 1 / 25.0 = 0.04s, rounded to 3 decimals
    assert all(np.isfinite(fr.timestamp_seconds) for fr in sampled)
    assert sampled[1].timestamp_seconds == round(sampled[1].frame_index / 25.0, 3)


def test_missing_video_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Could not open video"):
        read_video_metadata(tmp_path / "does_not_exist.mp4")
