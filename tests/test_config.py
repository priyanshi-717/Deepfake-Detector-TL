from src.config import margin_for


def test_margin_for_keeps_crop_size():
    assert margin_for("blazeface", 0.05) == 0.05
    m = margin_for("yunet", 0.05)
    assert abs(0.90 * (1 + 2 * m) - 1.10) < 1e-9