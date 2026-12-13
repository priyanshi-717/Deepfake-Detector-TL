import numpy as np

from src.eval.degradations import CONDITIONS


def _img():
    return np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)


def test_conditions_preserve_shape_dtype_and_are_deterministic():
    x = _img()
    for name, fn in CONDITIONS.items():
        if fn is None:
            continue
        a, b = fn(x, 3), fn(x, 3)
        assert a.shape == x.shape and a.dtype == np.uint8 and np.array_equal(a, b), name


def test_lowlight_is_darker():
    x = _img()
    assert CONDITIONS["lowlight_severe"](x, 0).mean() < 0.5 * x.mean()