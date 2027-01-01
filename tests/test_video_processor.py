from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from src.preprocessing import video_processor as vp


@pytest.mark.parametrize(
    ("frames", "requested", "expected"),
    [
        (10, 4, (0, 3, 6, 9)),
        (9, 1, (4,)),
        (1, 16, (0,)),
        (3, 8, (0, 1, 2)),
    ],
)
def test_select_frame_indices(frames, requested, expected):
    result = vp.select_frame_indices(frames, requested)
    assert result == expected
    assert tuple(sorted(set(result))) == result
    assert all(0 <= item < frames for item in result)
    if len(result) >= 2 and frames >= 2:
        assert result[0] == 0 and result[-1] == frames - 1


@pytest.mark.parametrize("count", [0, -1, True, 1.5, "2"])
def test_select_frame_indices_rejects_invalid_frame_counts(count):
    with pytest.raises(ValueError):
        vp.select_frame_indices(count, 2)


@pytest.mark.parametrize("requested", [0, -1, 33])
def test_select_frame_indices_rejects_out_of_range_samples(requested):
    with pytest.raises(ValueError):
        vp.select_frame_indices(10, requested)


@pytest.mark.parametrize("requested", [True, 2.0, "2"])
def test_select_frame_indices_rejects_non_integer_samples(requested):
    with pytest.raises(TypeError):
        vp.select_frame_indices(10, requested)


@pytest.fixture
def synthetic_video(tmp_path):
    path = tmp_path / "synthetic video.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24)
    )
    if not writer.isOpened():
        pytest.skip("Local OpenCV backend cannot create MJPEG AVI fixtures")
    colors = [(0, 0, 230), (0, 220, 0), (220, 0, 0), (30, 50, 70), (180, 120, 40)]
    for color in colors:
        writer.write(np.full((24, 32, 3), color, dtype=np.uint8))
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.fail("OpenCV did not produce the synthetic AVI fixture")
    return path, colors


def test_sample_video_decodes_uniform_rgb_frames_and_metadata(synthetic_video):
    path, colors = synthetic_video
    result = vp.sample_video_frames(path, 3)
    assert [f.frame_index for f in result.frames] == [0, 2, 4]
    assert [f.timestamp_seconds for f in result.frames] == pytest.approx([0.0, 0.2, 0.4])
    for frame, index in zip(result.frames, [0, 2, 4]):
        assert frame.image.shape == (24, 32, 3)
        assert frame.image.dtype == np.uint8
        assert frame.image[12, 16] == pytest.approx(colors[index][::-1], abs=12)
    assert result.metadata.reported_frame_count == 5
    assert result.metadata.reported_fps == pytest.approx(10.0)
    assert (result.metadata.reported_width, result.metadata.reported_height) == (32, 24)
    assert result.metadata.estimated_duration_seconds == pytest.approx(0.5)
    assert result.metadata.actual_sampled_frame_count == 3


def test_input_path_and_basic_validation(synthetic_video, tmp_path):
    path, _ = synthetic_video
    assert len(vp.sample_video_frames(str(path), 2).frames) == 2
    with pytest.raises(FileNotFoundError):
        vp.sample_video_frames(tmp_path / "missing.avi")
    empty = tmp_path / "empty.avi"
    empty.touch()
    with pytest.raises(vp.VideoProcessingError, match="empty"):
        vp.sample_video_frames(empty)
    unsupported = tmp_path / "movie.mkv"
    unsupported.write_bytes(b"not a video")
    with pytest.raises(vp.VideoProcessingError, match="Only"):
        vp.sample_video_frames(unsupported)
    invalid = tmp_path / "invalid.avi"
    invalid.write_bytes(b"RIFF\x10\x00\x00\x00AVI ")
    with pytest.raises(vp.VideoProcessingError, match="could not open"):
        vp.sample_video_frames(invalid)


def test_mp4_when_local_codec_is_available(tmp_path):
    path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (32, 24)
    )
    if not writer.isOpened():
        pytest.skip("Local OpenCV backend cannot create MP4/mp4v fixtures")
    for value in (40, 180):
        writer.write(np.full((24, 32, 3), value, dtype=np.uint8))
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.fail("OpenCV did not produce the synthetic MP4 fixture")
    result = vp.sample_video_frames(path, 2)
    assert [frame.frame_index for frame in result.frames] == [0, 1]


class FakeCapture:
    def __init__(self, props, frames, opened=True):
        self.props, self.frames, self.opened = props, frames, opened
        self.position = 0
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, key):
        return self.props.get(key, 0)

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        value = self.frames[self.position]
        self.position += 1
        return True, value

    def release(self):
        self.released = True


def fake_media(tmp_path):
    path = tmp_path / "mock.avi"
    path.write_bytes(b"RIFF\x10\x00\x00\x00AVI ")
    props = {
        cv2.CAP_PROP_FPS: 2.0,
        cv2.CAP_PROP_FRAME_COUNT: 4.0,
        cv2.CAP_PROP_FRAME_WIDTH: 4.0,
        cv2.CAP_PROP_FRAME_HEIGHT: 3.0,
    }
    frames = [np.zeros((3, 4, 3), dtype=np.uint8) for _ in range(4)]
    return path, props, frames


def test_capture_released_on_success_and_open_failure(monkeypatch, tmp_path):
    path, props, frames = fake_media(tmp_path)
    capture = FakeCapture(props, frames)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    vp.sample_video_frames(path, 2)
    assert capture.released
    capture = FakeCapture(props, frames, opened=False)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(vp.VideoProcessingError, match="could not open"):
        vp.sample_video_frames(path, 2)
    assert capture.released


@pytest.mark.parametrize(
    "key,value,match",
    [
        (cv2.CAP_PROP_FPS, math.nan, "FPS"),
        (cv2.CAP_PROP_FPS, math.inf, "FPS"),
        (cv2.CAP_PROP_FPS, 0.0, "FPS"),
        (cv2.CAP_PROP_FRAME_COUNT, math.nan, "frame-count"),
        (cv2.CAP_PROP_FRAME_COUNT, math.inf, "frame-count"),
        (cv2.CAP_PROP_FRAME_COUNT, 0.0, "frame-count"),
    ],
)
def test_rejects_invalid_metadata_and_releases(monkeypatch, tmp_path, key, value, match):
    path, props, frames = fake_media(tmp_path)
    props[key] = value
    capture = FakeCapture(props, frames)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(vp.VideoProcessingError, match=match):
        vp.sample_video_frames(path, 2)
    assert capture.released


def test_incomplete_decode_and_budget_exhaustion(monkeypatch, tmp_path):
    path, props, frames = fake_media(tmp_path)
    capture = FakeCapture(props, frames[:2])
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(vp.VideoProcessingError, match="decoding ended"):
        vp.sample_video_frames(path, 3)
    assert capture.released
    props[cv2.CAP_PROP_FRAME_COUNT] = 20.0
    props[cv2.CAP_PROP_FPS] = 1.0
    capture = FakeCapture(props, frames * 5)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(vp, "MAX_DECODED_FRAMES", 4)
    with pytest.raises(vp.VideoProcessingError, match="work budget"):
        vp.sample_video_frames(path, 2)
    assert capture.released


@pytest.mark.parametrize("limit_name,limit_value", [("MAX_VIDEO_BYTES", 8), ("MAX_VIDEO_DURATION_SECONDS", 0.1), ("MAX_VIDEO_DIMENSION", 2), ("MAX_VIDEO_PIXELS", 8)])
def test_rejects_size_duration_and_dimension_limits(monkeypatch, tmp_path, limit_name, limit_value):
    path, props, frames = fake_media(tmp_path)
    capture = FakeCapture(props, frames)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    monkeypatch.setattr(vp, limit_name, limit_value)
    with pytest.raises(vp.VideoProcessingError):
        vp.sample_video_frames(path, 2)
    assert capture.released is (limit_name != "MAX_VIDEO_BYTES")


def test_signature_and_actual_frame_shape_checks(monkeypatch, tmp_path):
    path, props, frames = fake_media(tmp_path)
    path.write_bytes(b"not a matching signature")
    with pytest.raises(vp.VideoProcessingError, match="signature"):
        vp.sample_video_frames(path, 2)
    path.write_bytes(b"RIFF\x10\x00\x00\x00AVI ")
    frames[0] = np.zeros((2, 2, 3), dtype=np.uint8)
    capture = FakeCapture(props, frames)
    monkeypatch.setattr(vp.cv2, "VideoCapture", lambda _: capture)
    with pytest.raises(vp.VideoProcessingError, match="dimensions disagree"):
        vp.sample_video_frames(path, 2)
    assert capture.released
