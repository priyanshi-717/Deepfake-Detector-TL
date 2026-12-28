from src.classifier import scores_from_logits

LABELS = {0: "Realism", 1: "Deepfake"}


def test_equal_logits_give_half_half():
    s = scores_from_logits([0.0, 0.0], LABELS)
    assert abs(s["Real"] - 0.5) < 1e-6 and abs(s["Fake"] - 0.5) < 1e-6


def test_fake_logit_wins():
    s = scores_from_logits([0.0, 5.0], LABELS)
    assert s["Fake"] > 0.99


def test_scores_sum_to_one():
    s = scores_from_logits([1.3, -0.4], LABELS)
    assert abs(s["Real"] + s["Fake"] - 1.0) < 1e-6
