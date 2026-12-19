import numpy as np
import pytest

from detector.aggregate import aggregate
from detector.face import matched_crop


def test_mean():
    assert aggregate([0.2, 0.4, 0.6]) == pytest.approx(0.4)


def test_median():
    assert aggregate([0.1, 0.2, 0.9], "median") == pytest.approx(0.2)


def test_topk():
    assert aggregate([0.1, 0.2, 0.8, 0.9], "topk", k=2) == pytest.approx(0.85)


def test_topk_larger_than_n():
    assert aggregate([0.5], "topk", k=3) == pytest.approx(0.5)


def test_empty_raises():
    with pytest.raises(ValueError):
        aggregate([])


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate([0.5], "max")


def test_matched_crop_is_square_and_scaled():
    img = np.zeros((300, 400, 3), np.uint8)
    crop = matched_crop(img, (150, 100, 250, 200), 0.5)  # face height 100 -> side 200
    assert crop.shape == (200, 200, 3)


def test_matched_crop_near_border():
    img = np.zeros((100, 100, 3), np.uint8)
    crop = matched_crop(img, (0, 0, 50, 50), 0.5)  # side 100, crop extends past the image
    assert crop.shape == (100, 100, 3)
