"""Behavioral unit and integration tests for ``src.face_extractor``."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Iterator
import urllib.request

import cv2
import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import (  # noqa: E402
    DEFAULT_MODEL_CACHE_DIR,
    ExtractedFace,
    MediaPipeFaceExtractor,
    clamp_and_pad_bbox,
    ensure_face_detector_model,
)

SAMPLE_FACE_URLS = (
    "https://storage.googleapis.com/mediapipe-assets/business-person.png",
    "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg",
    "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/two_people.jpg",
)


def _resize_even_bgr(bgr: np.ndarray, target_height: int = 480) -> np.ndarray:
    """Resize BGR image preserving aspect ratio with even dimensions for MP4 codecs."""
    orig_h, orig_w = bgr.shape[:2]
    scale = target_height / orig_h
    even_w = max(2, int(round(orig_w * scale)) // 2 * 2)
    even_h = max(2, target_height // 2 * 2)
    return cv2.resize(bgr, (even_w, even_h))


def _write_synthetic_mp4(
    output_path: Path,
    bgr_frames: list[np.ndarray],
    fps: float = 10.0,
) -> Path:
    """Write BGR frames to an MP4 file for real VideoCapture integration tests."""
    assert bgr_frames, "bgr_frames must be non-empty"
    height, width = bgr_frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    assert writer.isOpened(), f"Could not open VideoWriter for {output_path}"
    try:
        for frame in bgr_frames:
            writer.write(frame)
    finally:
        writer.release()
    return output_path


@pytest.fixture(scope="module")
def extractor() -> Iterator[MediaPipeFaceExtractor]:
    """Shared MediaPipeFaceExtractor instance across tests."""
    with MediaPipeFaceExtractor(
        min_detection_confidence=0.4,
        padding_ratio=0.25,
        output_size=(224, 224),
    ) as instance:
        yield instance


@pytest.fixture(scope="module")
def sample_face_image_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Download a single real sample portrait outside Git for E2E media tests."""
    media_dir = tmp_path_factory.mktemp("sample_media")
    for idx, url in enumerate(SAMPLE_FACE_URLS):
        suffix = Path(url).suffix or ".jpg"
        candidate_path = media_dir / f"sample_face_{idx}{suffix}"
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "deepfake-detector-pytest/1.0"},
            )
            with urllib.request.urlopen(request, timeout=15.0) as response:
                data = response.read()
            if not data:
                continue
            decoded = cv2.imdecode(
                np.frombuffer(data, dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            if decoded is None or decoded.size == 0:
                continue
            candidate_path.write_bytes(data)
            return candidate_path
        except Exception:
            continue

    pytest.skip("Network unavailable to fetch sample face image for E2E test")


@pytest.mark.parametrize(
    ("box", "image_size", "padding_ratio", "expected_corners"),
    [
        # Top-left corner clamps x1, y1 at 0 while expanding right/bottom
        ((5, 5, 40, 40), (200, 200), 0.25, (0, 0, 55, 55)),
        # Bottom-right corner clamps x2, y2 at image width/height
        ((165, 160, 40, 45), (200, 200), 0.25, (155, 148, 200, 200)),
        # Negative raw origin clamps cleanly to [0, width] x [0, height]
        ((-10, -5, 60, 60), (200, 200), 0.25, (0, 0, 65, 70)),
        # Excessive padding on centered face clamps to full frame
        ((60, 60, 80, 80), (200, 200), 2.0, (0, 0, 200, 200)),
        # Zero padding preserves exact interior box
        ((20, 30, 50, 60), (200, 200), 0.0, (20, 30, 70, 90)),
    ],
)
def test_clamp_and_pad_bbox_corners_and_edges(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    padding_ratio: float,
    expected_corners: tuple[int, int, int, int],
) -> None:
    origin_x, origin_y, box_w, box_h = box
    width, height = image_size
    result = clamp_and_pad_bbox(
        origin_x=origin_x,
        origin_y=origin_y,
        box_width=box_w,
        box_height=box_h,
        image_width=width,
        image_height=height,
        padding_ratio=padding_ratio,
    )
    assert result is not None
    x1, y1, x2, y2 = result
    assert 0 <= x1 < x2 <= width
    assert 0 <= y1 < y2 <= height
    assert result == expected_corners


@pytest.mark.parametrize(
    "box",
    [
        (250, 10, 40, 40),   # completely outside right bound
        (-100, 10, 40, 40),  # completely outside left bound
        (50, 50, 0, 40),     # zero width
        (50, 50, 40, -5),    # negative height
    ],
)
def test_clamp_and_pad_bbox_degenerate_or_out_of_bounds_returns_none(
    box: tuple[int, int, int, int],
) -> None:
    origin_x, origin_y, box_w, box_h = box
    assert (
        clamp_and_pad_bbox(
            origin_x=origin_x,
            origin_y=origin_y,
            box_width=box_w,
            box_height=box_h,
            image_width=200,
            image_height=200,
            padding_ratio=0.25,
        )
        is None
    )


def test_extractor_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError):
        MediaPipeFaceExtractor(min_detection_confidence=1.2)
    with pytest.raises(ValueError):
        MediaPipeFaceExtractor(min_detection_confidence=-0.1)
    with pytest.raises(ValueError):
        MediaPipeFaceExtractor(padding_ratio=-0.1)
    with pytest.raises(ValueError):
        MediaPipeFaceExtractor(output_size=(0, 224))


def test_ensure_face_detector_model_reuses_existing_cache_and_stays_outside_repo(
    tmp_path: Path,
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    assert repo_root not in DEFAULT_MODEL_CACHE_DIR.resolve().parents
    assert DEFAULT_MODEL_CACHE_DIR.resolve() != repo_root

    cached_model = tmp_path / "blaze_face_full_range.tflite"
    cached_model.write_bytes(b"placeholder-tflite-bytes")
    resolved = ensure_face_detector_model(cache_dir=tmp_path)
    assert resolved == cached_model.resolve()


def test_extract_from_rgb_zero_faces_on_blank_images(
    extractor: MediaPipeFaceExtractor,
) -> None:
    blank_black = np.zeros((240, 320, 3), dtype=np.uint8)
    blank_white = np.full((240, 320, 3), 255, dtype=np.uint8)

    assert extractor.extract_from_rgb(blank_black) == []
    assert extractor.extract_from_rgb(blank_white) == []


def test_extract_from_rgb_invalid_array_raises(
    extractor: MediaPipeFaceExtractor,
) -> None:
    grayscale = np.zeros((100, 100), dtype=np.uint8)
    rgba = np.zeros((100, 100, 4), dtype=np.uint8)

    with pytest.raises(ValueError):
        extractor.extract_from_rgb(grayscale)
    with pytest.raises(ValueError):
        extractor.extract_from_rgb(rgba)


def test_extract_from_image_missing_and_corrupt_files(
    tmp_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    with pytest.raises(FileNotFoundError):
        extractor.extract_from_image(tmp_path / "does_not_exist.jpg")

    empty_img = tmp_path / "empty.jpg"
    empty_img.write_bytes(b"")
    with pytest.raises(ValueError):
        extractor.extract_from_image(empty_img)

    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"not-a-valid-image-payload")
    with pytest.raises(ValueError):
        extractor.extract_from_image(corrupt_img)


def test_extract_from_video_missing_corrupt_and_invalid_args(
    tmp_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    with pytest.raises(FileNotFoundError):
        extractor.extract_from_video(tmp_path / "missing.mp4")

    empty_vid = tmp_path / "empty.mp4"
    empty_vid.write_bytes(b"")
    with pytest.raises(ValueError):
        extractor.extract_from_video(empty_vid)

    corrupt_vid = tmp_path / "corrupt.mp4"
    corrupt_vid.write_bytes(b"corrupt-mp4-header-and-payload")
    with pytest.raises(ValueError):
        extractor.extract_from_video(corrupt_vid)

    with pytest.raises(ValueError):
        extractor.extract_from_video(corrupt_vid, num_frames=0)
    with pytest.raises(ValueError):
        extractor.extract_from_video(corrupt_vid, max_faces_per_frame=0)


def test_extract_from_image_end_to_end(
    sample_face_image_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    source_bgr = cv2.imread(str(sample_face_image_path), cv2.IMREAD_COLOR)
    assert source_bgr is not None
    height, width = source_bgr.shape[:2]

    faces = extractor.extract_from_image(sample_face_image_path)
    assert len(faces) >= 1

    for face in faces:
        assert isinstance(face, ExtractedFace)
        assert face.crop_rgb.shape == (224, 224, 3)
        assert face.crop_rgb.dtype == np.uint8
        x1, y1, x2, y2 = face.bbox
        assert 0 <= x1 < x2 <= width
        assert 0 <= y1 < y2 <= height
        assert 0.4 <= face.confidence <= 1.0
        assert face.sharpness > 0.0
        assert face.frame_index is None
        assert face.timestamp_sec is None


def test_extract_from_image_multiface_sorted_and_native_output_size(
    tmp_path: Path,
    sample_face_image_path: Path,
) -> None:
    source_bgr = cv2.imread(str(sample_face_image_path), cv2.IMREAD_COLOR)
    assert source_bgr is not None
    resized_bgr = _resize_even_bgr(source_bgr, target_height=320)
    gap = np.full((resized_bgr.shape[0], 40, 3), 255, dtype=np.uint8)
    two_faces_bgr = np.hstack([resized_bgr, gap, resized_bgr])
    two_faces_path = tmp_path / "two_faces.jpg"
    assert cv2.imwrite(str(two_faces_path), two_faces_bgr)

    with MediaPipeFaceExtractor(output_size=None) as native_extractor:
        faces = native_extractor.extract_from_image(two_faces_path)

    assert len(faces) >= 2
    confidences = [face.confidence for face in faces]
    assert confidences == sorted(confidences, reverse=True)

    for face in faces:
        x1, y1, x2, y2 = face.bbox
        assert face.crop_rgb.shape == (y2 - y1, x2 - x1, 3)


def test_extract_from_video_uniform_sampling_and_blank_tail(
    tmp_path: Path,
    sample_face_image_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    source_bgr = cv2.imread(str(sample_face_image_path), cv2.IMREAD_COLOR)
    assert source_bgr is not None
    face_frame = _resize_even_bgr(source_bgr, target_height=480)
    frame_h, frame_w = face_frame.shape[:2]
    blank_frame = np.zeros_like(face_frame)

    # 18 face frames + 6 blank frames = 24 total frames at 10 fps
    frames = [face_frame] * 18 + [blank_frame] * 6
    video_path = _write_synthetic_mp4(tmp_path / "sample_24f.mp4", frames, fps=10.0)

    result = extractor.extract_from_video(
        video_path,
        num_frames=16,
        max_faces_per_frame=3,
    )
    assert result["total_frames"] == 24
    assert result["sampled_frames"] == 16
    assert result["fps"] == pytest.approx(10.0, abs=0.5)
    assert result["frames_without_faces"] >= 1
    assert len(result["faces"]) >= 1

    for face in result["faces"]:
        x1, y1, x2, y2 = face.bbox
        assert 0 <= x1 < x2 <= frame_w
        assert 0 <= y1 < y2 <= frame_h
        assert face.crop_rgb.shape == (224, 224, 3)
        assert face.frame_index is not None
        assert 0 <= face.frame_index < 24
        assert face.timestamp_sec is not None
        assert face.timestamp_sec >= 0.0


def test_extract_from_video_short_clip_under_num_frames(
    tmp_path: Path,
    sample_face_image_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    source_bgr = cv2.imread(str(sample_face_image_path), cv2.IMREAD_COLOR)
    assert source_bgr is not None
    face_frame = _resize_even_bgr(source_bgr, target_height=480)

    short_path = _write_synthetic_mp4(
        tmp_path / "short_5f.mp4",
        [face_frame] * 5,
        fps=10.0,
    )
    result = extractor.extract_from_video(short_path, num_frames=16)

    assert result["total_frames"] == 5
    assert result["sampled_frames"] == 5
    assert result["frames_without_faces"] == 0
    assert len(result["faces"]) >= 5


def test_extract_from_video_zero_face_clip(
    tmp_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    blank_video_path = _write_synthetic_mp4(
        tmp_path / "blank_6f.mp4",
        [blank_frame] * 6,
        fps=10.0,
    )
    result = extractor.extract_from_video(blank_video_path, num_frames=16)

    assert result["faces"] == []
    assert result["total_frames"] == 6
    assert result["sampled_frames"] == 6
    assert result["frames_without_faces"] == 6


def test_extract_from_video_saves_frames_and_faces(
    tmp_path: Path,
    sample_face_image_path: Path,
    extractor: MediaPipeFaceExtractor,
) -> None:
    source_bgr = cv2.imread(str(sample_face_image_path), cv2.IMREAD_COLOR)
    assert source_bgr is not None
    face_frame = _resize_even_bgr(source_bgr, target_height=480)

    video_path = _write_synthetic_mp4(
        tmp_path / "save_outputs_6f.mp4",
        [face_frame] * 6,
        fps=10.0,
    )
    frames_dir = tmp_path / "saved_frames"
    faces_dir = tmp_path / "saved_faces"

    result = extractor.extract_from_video(
        video_path,
        num_frames=4,
        save_frames_dir=frames_dir,
        save_faces_dir=faces_dir,
    )

    assert result["sampled_frames"] == 4
    assert len(result["saved_frame_paths"]) == 4
    assert all(p.is_file() and p.stat().st_size > 0 for p in result["saved_frame_paths"])
    assert len(result["saved_face_paths"]) >= 4
    assert all(p.is_file() and p.stat().st_size > 0 for p in result["saved_face_paths"])


def test_yunet_fallback_when_mediapipe_missing_libegl(
    monkeypatch: pytest.MonkeyPatch,
    sample_face_image_path: Path,
) -> None:
    """Fallback seamlessly to OpenCV YuNet if MediaPipe fails with OSError (e.g. missing libEGL.so.1)."""
    import src.face_extractor as fe

    def _raise_egl(*_args: object, **_kwargs: object) -> object:
        raise OSError("libEGL.so.1: cannot open shared object file: No such file or directory")

    monkeypatch.setattr(fe.mp, "Image", _raise_egl)

    with fe.MediaPipeFaceExtractor() as fallback_extractor:
        faces = fallback_extractor.extract_from_image(sample_face_image_path)
        assert fallback_extractor._use_yunet_fallback is True
        assert len(faces) >= 1
        assert faces[0].crop_rgb.shape == (224, 224, 3)
