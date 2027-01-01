"""Phase 0 smoke tests using synthetic inputs."""

import importlib
from pathlib import Path

import cv2
import numpy as np


def test_project_package_imports_from_checkout() -> None:
    package = importlib.import_module("src")
    package_path = Path(__file__).resolve().parents[1] / "src" / "__init__.py"

    assert Path(package.__file__).resolve() == package_path


def test_numpy_sums_array_by_column() -> None:
    pixels = np.array([[1, 2], [3, 4]], dtype=np.uint8)

    assert pixels.sum(axis=0).tolist() == [4, 6]


def test_opencv_converts_bgr_image_to_grayscale() -> None:
    image = np.array(
        [[[0, 0, 0], [255, 255, 255]], [[255, 0, 0], [0, 0, 255]]],
        dtype=np.uint8,
    )

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    assert grayscale.shape == (2, 2)
    assert grayscale.dtype == np.uint8
    assert grayscale.tolist() == [[0, 255], [29, 76]]
