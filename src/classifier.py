"""Stage 4: Pre-trained HuggingFace deepfake classifier (PyTorch + Transformers)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image

from src.pipeline import DetectedFace

DEFAULT_MODEL_NAME = "dima806/deepfake_vs_real_image_detection"
AVAILABLE_MODELS: dict[str, str] = {
    "ViT Deepfake vs Real (dima806)": "dima806/deepfake_vs_real_image_detection",
    "Deep-Fake-Detector v2 (prithivMLmods)": "prithivMLmods/Deep-Fake-Detector-v2-Model",
}

_FAKE_TOKENS = ("fake", "deepfake", "synthetic", "manipulated", "spoof", "generated", "ai")
_REAL_TOKENS = ("real", "realism", "authentic", "genuine", "bonafide", "human")


@dataclass(frozen=True)
class ClassificationResult:
    """Binary Real vs. Fake probability scores for a single face crop."""

    label: str
    confidence: float
    real_prob: float
    fake_prob: float
    raw_scores: dict[str, float]
    model_name: str


@dataclass(frozen=True)
class FacePrediction:
    """A detected face paired with its deepfake classification result."""

    face: DetectedFace
    prediction: ClassificationResult


def _resolve_binary_indices(id2label: dict[int, str]) -> tuple[int, int]:
    """Map a model's ``id2label`` dictionary to ``(real_idx, fake_idx)``.

    Raises ``ValueError`` if labels cannot be mapped unambiguously.
    """
    real_indices: list[int] = []
    fake_indices: list[int] = []

    for raw_idx, raw_label in id2label.items():
        idx = int(raw_idx)
        normalized = str(raw_label).strip().lower()
        words = set(re.findall(r"[a-z]+", normalized))
        is_fake = any(token in words for token in _FAKE_TOKENS)
        is_real = any(token in words for token in _REAL_TOKENS)

        if is_fake and not is_real:
            fake_indices.append(idx)
        elif is_real and not is_fake:
            real_indices.append(idx)

    if len(real_indices) != 1 or len(fake_indices) != 1:
        raise ValueError(
            f"Could not unambiguously map id2label={id2label} to Real/Fake classes "
            f"(matched real={real_indices}, fake={fake_indices})."
        )

    return real_indices[0], fake_indices[0]


def _to_pil_rgb(face_rgb: np.ndarray) -> Image.Image:
    """Validate and convert an HxWx3 RGB uint8 NumPy array to a PIL Image."""
    if face_rgb.ndim != 3 or face_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB face crop, got shape {face_rgb.shape}")
    if face_rgb.dtype != np.uint8:
        face_rgb = np.clip(face_rgb, 0, 255).astype(np.uint8)
    return Image.fromarray(face_rgb, mode="RGB")


class DeepfakeClassifier:
    """Wrapper around a HuggingFace ``AutoModelForImageClassification`` detector."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str | None = None,
        processor: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if processor is None or model is None:
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            self.processor = (
                processor
                if processor is not None
                else AutoImageProcessor.from_pretrained(model_name)
            )
            self.model = (
                model
                if model is not None
                else AutoModelForImageClassification.from_pretrained(model_name)
            )
        else:
            self.processor = processor
            self.model = model

        self.model.to(self.device)
        self.model.eval()

        id2label = getattr(self.model.config, "id2label", None)
        if not id2label:
            raise ValueError(f"Model '{model_name}' config does not define id2label.")
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in id2label.items()}
        self.real_idx, self.fake_idx = _resolve_binary_indices(self.id2label)

    def predict_batch(
        self,
        faces_rgb: list[np.ndarray],
        fake_threshold: float = 0.5,
    ) -> list[ClassificationResult]:
        """Classify a batch of cropped RGB face images as ``Real`` or ``Fake``."""
        if not 0.0 <= fake_threshold <= 1.0:
            raise ValueError(f"fake_threshold must be in [0, 1], got {fake_threshold}")
        if not faces_rgb:
            return []

        pil_images = [_to_pil_rgb(face) for face in faces_rgb]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in inputs.items()
        }

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu()

        results: list[ClassificationResult] = []
        for row in probs:
            raw_scores = {
                self.id2label[idx]: float(row[idx].item())
                for idx in sorted(self.id2label.keys())
            }
            real_prob = float(row[self.real_idx].item())
            fake_prob = float(row[self.fake_idx].item())
            if fake_prob >= fake_threshold:
                label = "Fake"
                confidence = fake_prob
            else:
                label = "Real"
                confidence = real_prob

            results.append(
                ClassificationResult(
                    label=label,
                    confidence=confidence,
                    real_prob=real_prob,
                    fake_prob=fake_prob,
                    raw_scores=raw_scores,
                    model_name=self.model_name,
                )
            )

        return results

    def predict_face(
        self,
        face_rgb: np.ndarray,
        fake_threshold: float = 0.5,
    ) -> ClassificationResult:
        """Classify a single cropped RGB face image."""
        return self.predict_batch([face_rgb], fake_threshold=fake_threshold)[0]

    def classify_detected_faces(
        self,
        faces: list[DetectedFace],
        fake_threshold: float = 0.5,
        use_unresized_crop: bool = True,
    ) -> list[FacePrediction]:
        """Classify a list of ``DetectedFace`` objects from the Week 1 pipeline."""
        if not faces:
            return []

        crops = [f.crop_rgb if use_unresized_crop else f.resized_rgb for f in faces]
        results = self.predict_batch(crops, fake_threshold=fake_threshold)
        return [FacePrediction(face=face, prediction=res) for face, res in zip(faces, results)]
