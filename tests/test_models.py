import pytest

from detector.models import find_fake_index


def test_real_fake():
    assert find_fake_index({0: "Real", 1: "Fake"}) == 1


def test_realism_deepfake():
    assert find_fake_index({0: "Realism", 1: "Deepfake"}) == 1


def test_fake_first():
    assert find_fake_index({0: "fake", 1: "real"}) == 0


def test_artificial_human():
    assert find_fake_index({0: "artificial", 1: "human"}) == 0


def test_only_real_label_known():
    assert find_fake_index({0: "LABEL_0", 1: "real"}) == 0


def test_override_by_name():
    assert find_fake_index({0: "LABEL_0", 1: "LABEL_1"}, override="LABEL_1") == 1


def test_unknown_raises():
    with pytest.raises(ValueError):
        find_fake_index({0: "LABEL_0", 1: "LABEL_1"})
