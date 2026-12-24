"""Face cropping utilities for saving detected face regions as JPG images."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np


def clamp_face_box(
    image_shape: tuple[int, ...],
    face: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    """Clamp a face box to image bounds.

    Args:
        image_shape: Shape of the source image. The first two values are height
            and width.
        face: Bounding-box dictionary with keys `"x"`, `"y"`, `"width"`, and
            `"height"`.

    Returns:
        `(x1, y1, x2, y2)` in pixel coordinates, or `None` when the box is
        malformed, non-positive, or fully outside the image.
    """
    try:
        x = int(face["x"])
        y = int(face["y"])
        width = int(face["width"])
        height = int(face["height"])
    except (KeyError, TypeError, ValueError):
        return None

    if width <= 0 or height <= 0:
        return None

    img_height = int(image_shape[0])
    img_width = int(image_shape[1])
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(img_width, x + width)
    y2 = min(img_height, y + height)
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def crop_faces(
    image: np.ndarray,
    faces: list[dict[str, Any]],
    output_dir: str | Path,
    prefix: str = "face",
) -> list[Path]:
    """Crop detected faces from an image and save each one as a JPG file.

    Args:
        image: Input image as a NumPy array (for example, an OpenCV BGR frame).
        faces: List of face bounding-box dictionaries, where each dictionary
            contains integer keys `"x"`, `"y"`, `"width"`, and `"height"`.
        output_dir: Directory where cropped face JPGs will be saved. Created
            automatically if it does not exist.
        prefix: Optional filename prefix for saved crops. Defaults to `"face"`,
            producing files such as `face_000.jpg`, `face_001.jpg`, etc.

    Returns:
        A list of `Path` objects pointing to the successfully saved JPG images.
        Returns an empty list if no faces are provided or all crops are invalid.

    Raises:
        TypeError: If `image` is not a NumPy `ndarray`.
        ValueError: If `image` is empty or does not have 2 or 3 dimensions.
        OSError: If a crop image cannot be written.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy ndarray.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.ndim not in (2, 3):
        raise ValueError("image must be a 2D grayscale or 3D color NumPy array.")

    # Ensure the output directory exists even if no valid faces are saved.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Handle the case where no faces were detected.
    if not faces:
        return []

    clean_prefix = prefix.strip() or "face"
    saved_paths: list[Path] = []

    for face in faces:
        clamped = clamp_face_box(image.shape, face)
        if clamped is None:
            continue

        x1, y1, x2, y2 = clamped
        # Slice the face region using NumPy array indexing: [rows, cols].
        face_crop = image[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        output_file = output_path / f"{clean_prefix}_{len(saved_paths):03d}.jpg"
        if not cv2.imwrite(str(output_file), face_crop):
            raise OSError(f"Failed to write cropped face to {output_file}")
        saved_paths.append(output_file)

    return saved_paths
