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


def test_normalize_scores_word_boundary_portrait_and_non_fake() -> None:
    # "portrait" must not trigger substring match on "ai"
    fake_p, real_p, label = normalize_fake_real_scores({"portrait": 0.85, "real": 0.15})
    assert fake_p == 0.0
    assert real_p == 1.0
    assert label == "Real"

    fake_p2, real_p2, label2 = normalize_fake_real_scores({"portrait": 0.85, "ai": 0.15})
    assert fake_p2 == 0.15
    assert real_p2 == 0.85
    assert label2 == "Real"

    # "non_fake" must map to real rather than matching "fake"
    fake_p3, real_p3, label3 = normalize_fake_real_scores({"non_fake": 0.85, "fake": 0.15})
    assert fake_p3 == 0.15
    assert real_p3 == 0.85
    assert label3 == "Real"

    # Additional real/fake tokens + negation reset after consuming one token
    fake_p4, real_p4, label4 = normalize_fake_real_scores(
        {"generated": 0.72, "pristine": 0.18, "natural": 0.10}
    )
    assert fake_p4 == 0.72
    assert real_p4 == 0.28
    assert label4 == "Fake"

    fake_p5, real_p5, label5 = normalize_fake_real_scores({"not_fake_real": 0.85, "fake": 0.15})
    assert fake_p5 == 0.15
    assert real_p5 == 0.85
    assert label5 == "Real"


def test_normalize_scores_verdict_matches_rounded_probability() -> None:
    fake_p, real_p, label = normalize_fake_real_scores(
        {"Fake": 0.49996, "Real": 0.50004}, threshold=0.5
    )
    assert fake_p == 0.5
    assert real_p == 0.5
    assert round(fake_p + real_p, 4) == 1.0
    assert label == "Fake"


def test_ensemble_predictions_averages_and_weights() -> None:
    p1 = ClassificationPrediction("m1", "Model 1", "Fake", 0.8, 0.2, {"Fake": 0.8, "Real": 0.2})
    p2 = ClassificationPrediction("m2", "Model 2", "Real", 0.4, 0.6, {"Fake": 0.4, "Real": 0.6})
    fake_p, real_p, label = ensemble_predictions([p1, p2], threshold=0.5)
    assert fake_p == 0.6
    assert real_p == 0.4
    assert label == "Fake"

    w_fake, w_real, w_label = ensemble_predictions([p1, p2], threshold=0.5, weights=[1.0, 3.0])
    assert w_fake == 0.5
    assert w_real == 0.5
    assert w_label == "Fake"

    with pytest.raises(ValueError):
        ensemble_predictions([p1, p2], weights=[1.0])
    with pytest.raises(ValueError):
        ensemble_predictions([p1, p2], weights=[-1.0, 1.0])
    with pytest.raises(ValueError):
        ensemble_predictions([p1, p2], weights=[0.0, 0.0])


def test_ensemble_empty_raises() -> None:
    with pytest.raises(ValueError):
        ensemble_predictions([])


def test_single_logit_sigmoid_classifier_batch() -> None:
    class _SingleLogitModel:
        config = SimpleNamespace(id2label={0: "LABEL_0"})

        def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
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


def test_single_logit_inverted_real_id2label() -> None:
    class _InvertedSingleLogitModel:
        config = SimpleNamespace(id2label={0: "Real"})

        def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            # High positive logit means high P(Real) -> low P(Fake)
            return SimpleNamespace(logits=torch.tensor([[3.0], [-3.0]]))

    det = DeepfakeDetector("custom_single_real", device="cpu", threshold=0.5)
    det._processor = lambda images, return_tensors: {
        "pixel_values": torch.zeros((len(images), 3, 16, 16))
    }
    det._model = _InvertedSingleLogitModel()

    preds = det.predict_batch([Image.new("RGB", (32, 32)), Image.new("RGB", (32, 32))])
    assert preds[0].label == "Real"
    assert preds[0].fake_probability < 0.1
    assert preds[1].label == "Fake"
    assert preds[1].fake_probability > 0.9


def test_softmax_predict_batch_chunking_and_threshold_override() -> None:
    seen_batches: list[int] = []

    class _SoftmaxModel:
        config = SimpleNamespace(id2label={0: "Real", 1: "Fake"})

        def __call__(self, pixel_values: torch.Tensor) -> SimpleNamespace:
            n = pixel_values.shape[0]
            seen_batches.append(n)
            # Predict ~0.62 Fake probability for every sample
            logits = torch.tensor([[0.0, 0.5]] * n)
            return SimpleNamespace(logits=logits)

    det = DeepfakeDetector("siglip_v1", device="cpu", threshold=0.5)
    det._processor = lambda images, return_tensors: {
        "pixel_values": torch.zeros((len(images), 3, 16, 16))
    }
    det._model = _SoftmaxModel()

    crops = [Image.new("RGB", (32, 32)) for _ in range(5)]
    preds_low_thresh = det.predict_batch(crops, threshold=0.5, batch_size=2)
    assert seen_batches == [2, 2, 1]
    assert len(preds_low_thresh) == 5
    assert all(p.label == "Fake" for p in preds_low_thresh)

    preds_high_thresh = det.predict_batch(crops, threshold=0.7, batch_size=3)
    assert all(p.label == "Real" for p in preds_high_thresh)
    assert det.threshold == 0.5  # threshold override must not mutate detector state
