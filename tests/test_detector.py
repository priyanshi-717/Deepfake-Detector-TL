from __future__ import annotations

from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from src.detector import (
    ClassificationPrediction,
    DeepfakeDetector,
    ensemble_predictions,
    normalize_fake_real_scores,
)


def test_normalize_scores_realism_vs_deepfake() -> None:
    fake_p, real_p, label = normalize_fake_real_scores({"Realism": 0.2, "Deepfake": 0.8})
    assert fake_p == 0.8
    assert real_p == 0.2
    assert label == "Fake"


def test_normalize_scores_three_class_ai_deepfake_real() -> None:
    fake_p, real_p, label = normalize_fake_real_scores(
        {"AI": 0.35, "Deepfake": 0.45, "Real": 0.20}
    )
    assert fake_p == 0.8
    assert real_p == 0.2
    assert label == "Fake"


def test_normalize_scores_real_verdict() -> None:
    fake_p, real_p, label = normalize_fake_real_scores({"Fake": 0.12, "Real": 0.88})
    assert fake_p == 0.12
    assert real_p == 0.88
    assert label == "Real"


def test_ensemble_predictions_averages_probabilities() -> None:
    p1 = ClassificationPrediction("m1", "Model 1", "Fake", 0.8, 0.2, {"Fake": 0.8, "Real": 0.2})
    p2 = ClassificationPrediction("m2", "Model 2", "Real", 0.4, 0.6, {"Fake": 0.4, "Real": 0.6})
    fake_p, real_p, label = ensemble_predictions([p1, p2], threshold=0.5)
    assert fake_p == 0.6
    assert real_p == 0.4
    assert label == "Fake"


def test_ensemble_empty_raises() -> None:
    with pytest.raises(ValueError):
        ensemble_predictions([])


def test_single_logit_sigmoid_classifier_batch() -> None:
    class _SingleLogitModel:
        config = SimpleNamespace(id2label={0: "LABEL_0"})

        def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            # Batch of 2 logits: high fake (+2.5) and low fake (-2.5)
            return SimpleNamespace(logits=torch.tensor([[2.5], [-2.5]]))

    det = DeepfakeDetector("community_vit", device="cpu", threshold=0.5)
    det._processor = lambda images, return_tensors: {
        "pixel_values": torch.zeros((len(images), 3, 16, 16))
    }
    det._model = _SingleLogitModel()

    preds = det.predict_batch([Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))])
    assert len(preds) == 2
    assert preds[0].label == "Fake"
    assert preds[0].fake_probability > 0.9
    assert preds[1].label == "Real"
    assert preds[1].fake_probability < 0.1
