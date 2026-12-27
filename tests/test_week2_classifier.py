"""Unit tests for Stage 4 deepfake classifier and annotation helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.classifier import (
    DeepfakeClassifier,
    _resolve_binary_indices,
)
from src.face_detector import BoundingBox
from src.pipeline import DetectedFace


class _FakeProcessor:
    def __call__(self, images, return_tensors="pt"):
        batch_size = len(images)
        return {"pixel_values": torch.zeros((batch_size, 3, 224, 224), dtype=torch.float32)}


class _FakeModel:
    def __init__(self, id2label: dict[int, str], logits: torch.Tensor) -> None:
        self.config = SimpleNamespace(id2label=id2label)
        self._logits = logits
        self.eval_called = False

    def to(self, device):
        return self

    def eval(self):
        self.eval_called = True
        return self

    def __call__(self, pixel_values):
        return SimpleNamespace(logits=self._logits[: pixel_values.shape[0]])


def _make_detected_face(face_idx: int = 0) -> DetectedFace:
    img = np.full((224, 224, 3), fill_value=120, dtype=np.uint8)
    box = BoundingBox(x=10, y=10, width=100, height=100, confidence=0.92)
    return DetectedFace(
        frame_index=0,
        timestamp_sec=0.0,
        face_index=face_idx,
        box=box,
        padded_xyxy=(0, 0, 120, 120),
        crop_rgb=img,
        resized_rgb=img,
    )


class Week2ClassifierTests(unittest.TestCase):
    def test_resolve_binary_indices_handles_label_orders(self) -> None:
        self.assertEqual(_resolve_binary_indices({0: "Real", 1: "Fake"}), (0, 1))
        self.assertEqual(_resolve_binary_indices({0: "Deepfake", 1: "Realism"}), (1, 0))
        self.assertEqual(_resolve_binary_indices({0: "REAL", 1: "FAKE"}), (0, 1))

    def test_resolve_binary_indices_rejects_ambiguous_labels(self) -> None:
        with self.assertRaises(ValueError):
            _resolve_binary_indices({0: "cat", 1: "dog"})
        with self.assertRaises(ValueError):
            _resolve_binary_indices({0: "Real vs Fake", 1: "Other"})

    def test_predict_batch_returns_real_and_fake_probs(self) -> None:
        logits = torch.tensor([[3.0, 0.0], [0.0, 3.0]], dtype=torch.float32)
        fake_model = _FakeModel(id2label={0: "Real", 1: "Fake"}, logits=logits)
        classifier = DeepfakeClassifier(
            model_name="stub-model",
            device="cpu",
            processor=_FakeProcessor(),
            model=fake_model,
        )

        self.assertTrue(fake_model.eval_called)
        face = np.zeros((100, 100, 3), dtype=np.uint8)
        results = classifier.predict_batch([face, face])

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].label, "Real")
        self.assertAlmostEqual(results[0].real_prob + results[0].fake_prob, 1.0, places=5)
        self.assertGreater(results[0].real_prob, 0.9)
        self.assertEqual(results[1].label, "Fake")
        self.assertGreater(results[1].fake_prob, 0.9)

    def test_predict_batch_handles_reversed_label_indices(self) -> None:
        # Index 0 is Fake, Index 1 is Real.
        logits = torch.tensor([[4.0, 0.0]], dtype=torch.float32)
        fake_model = _FakeModel(id2label={0: "Deepfake", 1: "Realism"}, logits=logits)
        classifier = DeepfakeClassifier(
            model_name="stub-reversed",
            device="cpu",
            processor=_FakeProcessor(),
            model=fake_model,
        )
        res = classifier.predict_face(np.zeros((80, 80, 3), dtype=np.uint8))
        self.assertEqual(res.label, "Fake")
        self.assertGreater(res.fake_prob, 0.95)
        self.assertLess(res.real_prob, 0.05)

    def test_predict_batch_empty_and_threshold(self) -> None:
        logits = torch.tensor([[0.0, 0.4]], dtype=torch.float32)  # fake_prob ~ 0.5987
        fake_model = _FakeModel(id2label={0: "Real", 1: "Fake"}, logits=logits)
        classifier = DeepfakeClassifier(
            model_name="stub-thresh",
            device="cpu",
            processor=_FakeProcessor(),
            model=fake_model,
        )
        self.assertEqual(classifier.predict_batch([]), [])
        face = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertEqual(classifier.predict_face(face, fake_threshold=0.5).label, "Fake")
        self.assertEqual(classifier.predict_face(face, fake_threshold=0.7).label, "Real")

    def test_classify_detected_faces_links_metadata(self) -> None:
        logits = torch.tensor([[2.0, -2.0]], dtype=torch.float32)
        fake_model = _FakeModel(id2label={0: "Real", 1: "Fake"}, logits=logits)
        classifier = DeepfakeClassifier(
            model_name="stub-detected",
            device="cpu",
            processor=_FakeProcessor(),
            model=fake_model,
        )
        detected = [_make_detected_face(0)]
        preds = classifier.classify_detected_faces(detected)
        self.assertEqual(len(preds), 1)
        self.assertIs(preds[0].face, detected[0])
        self.assertEqual(preds[0].prediction.label, "Real")


if __name__ == "__main__":
    unittest.main()
