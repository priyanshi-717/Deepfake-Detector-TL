"""Decode JPEG and PNG images into the project's canonical RGB format."""

from __future__ import annotations

from os import PathLike
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

RGBImage = NDArray[np.uint8]

MAX_INPUT_BYTES = 10 * 1024 * 1024
"""Maximum compressed input size (10 MiB)."""
MAX_IMAGE_PIXELS = 40_000_000
"""Maximum decoded image area (40 megapixels, checked after decode)."""
MAX_IMAGE_DIMENSION = 12_000
"""Maximum decoded width or height (checked after decode)."""


class ImageProcessingError(ValueError):
    """Raised when image data cannot be decoded or violates the image policy."""


def load_image(path: str | PathLike[str]) -> RGBImage:
    """Read a JPEG or PNG path and return an HWC, three-channel RGB uint8 array.

    The encoded file is limited to :data:`MAX_INPUT_BYTES`. File extensions are
    ignored; the encoded signature and actual OpenCV decode determine the format.
    """
    image_path = Path(path)
    try:
        size = image_path.stat().st_size
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ImageProcessingError(f"Cannot access image path: {image_path}") from exc

    if size == 0:
        raise ImageProcessingError("Image file is empty")
    if size > MAX_INPUT_BYTES:
        raise ImageProcessingError(
            f"Encoded image exceeds the {MAX_INPUT_BYTES}-byte input limit"
        )

    try:
        encoded = image_path.read_bytes()
    except OSError as exc:
        raise ImageProcessingError(f"Cannot read image file: {image_path}") from exc
    return decode_image(encoded)


def decode_image(encoded: bytes | bytearray | memoryview) -> RGBImage:
    """Decode JPEG/PNG bytes into an HWC, three-channel RGB uint8 array.

    Grayscale inputs are replicated across RGB channels. For four-channel inputs,
    the alpha channel is discarded without compositing. Other channel layouts,
    formats, empty data, malformed images, and over-limit inputs raise
    :class:`ImageProcessingError`.
    """
    if not isinstance(encoded, (bytes, bytearray, memoryview)):
        raise TypeError("encoded image must be bytes, bytearray, or memoryview")
    if len(encoded) == 0:
        raise ImageProcessingError("Encoded image data is empty")
    encoded_size = memoryview(encoded).nbytes
    if encoded_size > MAX_INPUT_BYTES:
        raise ImageProcessingError(
            f"Encoded image exceeds the {MAX_INPUT_BYTES}-byte input limit"
        )
    data = bytes(encoded)

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        pass
    elif data.startswith(b"\xff\xd8\xff"):
        pass
    else:
        raise ImageProcessingError("Unsupported image format; only JPEG and PNG are accepted")

    buffer = np.frombuffer(data, dtype=np.uint8)
    try:
        decoded = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ImageProcessingError("OpenCV failed to decode image data") from exc
    if decoded is None or decoded.size == 0:
        raise ImageProcessingError("Image data is malformed or corrupted")

    if decoded.dtype != np.uint8:
        raise ImageProcessingError(f"Unsupported decoded image dtype: {decoded.dtype}")
    if decoded.ndim == 2:
        height, width = decoded.shape
        channels = 1
    elif decoded.ndim == 3:
        height, width, channels = decoded.shape
    else:
        raise ImageProcessingError(f"Unsupported decoded image shape: {decoded.shape}")
    if height <= 0 or width <= 0:
        raise ImageProcessingError("Decoded image dimensions must be positive")
    if max(height, width) > MAX_IMAGE_DIMENSION:
        raise ImageProcessingError(
            f"Decoded image exceeds the {MAX_IMAGE_DIMENSION}-pixel side limit"
        )
    if height * width > MAX_IMAGE_PIXELS:
        raise ImageProcessingError(
            f"Decoded image exceeds the {MAX_IMAGE_PIXELS}-pixel dimension limit"
        )
    if channels not in (1, 3, 4):
        raise ImageProcessingError(f"Unsupported decoded channel count: {channels}")

    try:
        if channels == 1:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_GRAY2RGB)
        elif channels == 3:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
        else:
            rgb = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGB)
    except cv2.error as exc:
        raise ImageProcessingError("OpenCV failed to convert decoded image to RGB") from exc

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ImageProcessingError("Decoded image did not produce an RGB uint8 array")
    return rgb
