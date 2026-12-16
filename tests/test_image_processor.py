"""Synthetic tests for the image decoding contract."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.preprocessing import ImageProcessingError, decode_image, load_image


def _encode(image: np.ndarray, extension: str = ".png") -> bytes:
    success, encoded = cv2.imencode(extension, image)
    assert success
    return encoded.tobytes()


def test_decodes_png_bytes_to_exact_rgb_pixels() -> None:
    bgr = np.array([[[5, 25, 240], [200, 10, 30]]], dtype=np.uint8)

    rgb = decode_image(_encode(bgr))

    assert rgb.shape == (1, 2, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, np.array([[[240, 25, 5], [30, 10, 200]]], dtype=np.uint8))


def test_decodes_jpeg_with_lossy_tolerance() -> None:
    bgr = np.full((16, 16, 3), (30, 110, 210), dtype=np.uint8)

    rgb = decode_image(_encode(bgr, ".jpg"))

    assert rgb.shape == (16, 16, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_allclose(rgb.mean(axis=(0, 1)), [210, 110, 30], atol=3)


def test_loads_image_from_path_and_matches_byte_decoder(tmp_path: Path) -> None:
    bgr = np.array([[[0, 40, 255], [120, 50, 10]]], dtype=np.uint8)
    path = tmp_path / "image with café name.png"
    path.write_bytes(_encode(bgr))

    from_path = load_image(path)
    from_bytes = decode_image(path.read_bytes())

    np.testing.assert_array_equal(from_path, from_bytes)
    np.testing.assert_array_equal(from_path[0, 0], [255, 40, 0])


def test_grayscale_is_replicated_across_rgb() -> None:
    gray = np.array([[0, 91], [255, 7]], dtype=np.uint8)

    rgb = decode_image(_encode(gray))

    assert rgb.shape == (2, 2, 3)
    assert rgb.dtype == np.uint8
    np.testing.assert_array_equal(rgb, np.repeat(gray[:, :, None], 3, axis=2))


def test_alpha_channel_is_discarded_without_compositing() -> None:
    bgra = np.array([[[12, 34, 56, 0], [100, 150, 200, 128]]], dtype=np.uint8)

    rgb = decode_image(_encode(bgra))

    np.testing.assert_array_equal(rgb, np.array([[[56, 34, 12], [200, 150, 100]]], dtype=np.uint8))


def test_missing_path_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.png")


def test_empty_path_and_empty_bytes_raise(tmp_path: Path) -> None:
    path = tmp_path / "empty.png"
    path.touch()

    with pytest.raises(ImageProcessingError, match="empty"):
        load_image(path)
    with pytest.raises(ImageProcessingError, match="empty"):
        decode_image(b"")


@pytest.mark.parametrize("data", [b"not an image", b"\x89PNG\r\n\x1a\ntruncated"])
def test_malformed_or_corrupt_image_raises(data: bytes) -> None:
    with pytest.raises(ImageProcessingError):
        decode_image(data)


def test_unsupported_format_and_invalid_input_type_raise() -> None:
    with pytest.raises(ImageProcessingError, match="only JPEG and PNG"):
        decode_image(_encode(np.zeros((2, 2, 3), dtype=np.uint8), ".bmp"))
    with pytest.raises(TypeError, match="must be bytes"):
        decode_image("not bytes")  # type: ignore[arg-type]


def test_encoded_size_limit_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.preprocessing.image_processor as processor

    monkeypatch.setattr(processor, "MAX_INPUT_BYTES", 8)
    with pytest.raises(ImageProcessingError, match="input limit"):
        decode_image(_encode(np.zeros((2, 2, 3), dtype=np.uint8)))


def test_decoded_pixel_limit_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.preprocessing.image_processor as processor

    monkeypatch.setattr(processor, "MAX_IMAGE_PIXELS", 3)
    with pytest.raises(ImageProcessingError, match="dimension limit"):
        decode_image(_encode(np.zeros((2, 2, 3), dtype=np.uint8)))


def test_decoded_side_limit_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.preprocessing.image_processor as processor

    monkeypatch.setattr(processor, "MAX_IMAGE_DIMENSION", 1)
    with pytest.raises(ImageProcessingError, match="side limit"):
        decode_image(_encode(np.zeros((2, 2, 3), dtype=np.uint8)))


def test_path_size_limit_is_checked_before_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import src.preprocessing.image_processor as processor

    path = tmp_path / "large.png"
    path.write_bytes(_encode(np.zeros((2, 2, 3), dtype=np.uint8)))
    monkeypatch.setattr(processor, "MAX_INPUT_BYTES", 8)

    with pytest.raises(ImageProcessingError, match="input limit"):
        load_image(path)
