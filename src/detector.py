"""Pre-trained HuggingFace deepfake classification models and ensemble helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


@dataclass(frozen=True)
class ModelConfig:
    """Metadata describing a supported HuggingFace image classifier."""

    key: str
    display_name: str
    repo_id: str
    architecture: str
    notes: str


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "community_vit": ModelConfig(
        key="community_vit",
        display_name="CommunityForensics ViT-Small",
        repo_id="buildborderless/CommunityForensics-DeepfakeDet-ViT",
        architecture="ViT-Small (384px, Community Forensics)",
        notes="Lightweight ViT-Small binary classifier (sigmoid head) trained across thousands of generators.",
    ),
    "siglip_v1": ModelConfig(
        key="siglip_v1",
        display_name="SigLIP2 Deepfake Detector v1",
        repo_id="prithivMLmods/deepfake-detector-model-v1",
        architecture="SigLIP2 (google/siglip2-base-patch16-512)",
        notes="SigLIP2 vision encoder fine-tuned for Fake vs. Real face detection.",
    ),
    "vit_v2": ModelConfig(
        key="vit_v2",
        display_name="ViT Deepfake Detector v2",
        repo_id="prithivMLmods/Deep-Fake-Detector-v2-Model",
        architecture="ViT (google/vit-base-patch16-224-in21k)",
        notes="Binary ViT classifier distinguishing Realism vs. Deepfake face crops.",
    ),
    "vit_dima806": ModelConfig(
        key="vit_dima806",
        display_name="ViT Deepfake vs Real (dima806)",
        repo_id="dima806/deepfake_vs_real_image_detection",
        architecture="ViT (vit-base-patch16-224)",
        notes="Alternative ViT baseline trained on real vs. fake facial images.",
    ),
}

DEFAULT_PRIMARY_MODEL = "community_vit"
DEFAULT_SECONDARY_MODEL = "siglip_v1"

_FAKE_LABEL_TOKENS = ("fake", "deepfake", "ai", "synthetic", "spoof", "manipulated")
_REAL_LABEL_TOKENS = ("real", "realism", "authentic", "genuine", "human")


@dataclass(frozen=True)
class ClassificationPrediction:
    """Normalized prediction returned for a single face crop."""

    model_key: str
    model_name: str
    label: str
    fake_probability: float
    real_probability: float
    raw_scores: dict[str, float]


def resolve_device(preferred: str | None = None) -> torch.device:
    """Pick the best available PyTorch compute device."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_fake_real_scores(
    raw_scores: dict[str, float],
    threshold: float = 0.5,
) -> tuple[float, float, str]:
    """Map model-specific class labels onto standardized Fake/Real probabilities."""
    fake_mass = 0.0
    real_mass = 0.0

    for label, prob in raw_scores.items():
        lowered = label.strip().lower()
        if any(token in lowered for token in _FAKE_LABEL_TOKENS):
            fake_mass += float(prob)
        elif any(token in lowered for token in _REAL_LABEL_TOKENS):
            real_mass += float(prob)

    total = fake_mass + real_mass
    if total > 0.0:
        fake_prob = max(0.0, min(1.0, fake_mass / total))
    elif len(raw_scores) == 2:
        # Fallback if a custom checkpoint uses generic LABEL_0 / LABEL_1 names.
        ordered = list(raw_scores.values())
        fake_prob = float(ordered[1])
    else:
        fake_prob = 0.5

    real_prob = 1.0 - fake_prob
    verdict = "Fake" if fake_prob >= threshold else "Real"
    return round(fake_prob, 4), round(real_prob, 4), verdict


class DeepfakeDetector:
    """Wrapper around HuggingFace AutoModelForImageClassification models."""

    def __init__(
        self,
        model_key: str = DEFAULT_PRIMARY_MODEL,
        device: str | None = None,
        threshold: float = 0.5,
    ) -> None:
        if model_key in MODEL_REGISTRY:
            self.config = MODEL_REGISTRY[model_key]
        else:
            self.config = ModelConfig(
                key=model_key,
                display_name=model_key,
                repo_id=model_key,
                architecture="Custom HuggingFace Image Classifier",
                notes="Custom model identifier.",
            )
        self.device = resolve_device(device)
        self.threshold = threshold
        self._processor = None
        self._model = None

    def load(self) -> None:
        """Download and initialize processor and model weights lazily."""
        if self._model is not None and self._processor is not None:
            return
        self._processor = AutoImageProcessor.from_pretrained(self.config.repo_id)
        self._model = AutoModelForImageClassification.from_pretrained(self.config.repo_id)
        self._model.to(self.device)
        self._model.eval()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def predict(self, image: Image.Image) -> ClassificationPrediction:
        """Run inference on a single RGB face crop."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[Image.Image]) -> list[ClassificationPrediction]:
        """Run batched inference on one or more face crops."""
        if not images:
            return []
        self.load()
        assert self._processor is not None and self._model is not None

        rgb_images = [img.convert("RGB") for img in images]
        inputs = self._processor(images=rgb_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits.detach().cpu()

        id2label = getattr(self._model.config, "id2label", {}) or {}
        results: list[ClassificationPrediction] = []
        if logits.shape[-1] == 1:
            fake_probs = torch.sigmoid(logits.squeeze(-1)).tolist()
            if isinstance(fake_probs, float):
                fake_probs = [fake_probs]
            for fake_p in fake_probs:
                fake_p_clamped = round(max(0.0, min(1.0, float(fake_p))), 4)
                real_p_clamped = round(1.0 - fake_p_clamped, 4)
                verdict = "Fake" if fake_p_clamped >= self.threshold else "Real"
                results.append(
                    ClassificationPrediction(
                        model_key=self.config.key,
                        model_name=self.config.display_name,
                        label=verdict,
                        fake_probability=fake_p_clamped,
                        real_probability=real_p_clamped,
                        raw_scores={"Fake": fake_p_clamped, "Real": real_p_clamped},
                    )
                )
            return results

        probs = torch.softmax(logits, dim=-1).tolist()
        for row in probs:
            raw_scores = {
                str(id2label.get(idx, id2label.get(str(idx), f"LABEL_{idx}"))): round(float(p), 4)
                for idx, p in enumerate(row)
            }
            fake_prob, real_prob, verdict = normalize_fake_real_scores(
                raw_scores,
                threshold=self.threshold,
            )
            results.append(
                ClassificationPrediction(
                    model_key=self.config.key,
                    model_name=self.config.display_name,
                    label=verdict,
                    fake_probability=fake_prob,
                    real_probability=real_prob,
                    raw_scores=raw_scores,
                )
            )
        return results


def ensemble_predictions(
    predictions: Iterable[ClassificationPrediction],
    threshold: float = 0.5,
) -> tuple[float, float, str]:
    """Average normalized fake probabilities across multiple models."""
    preds = list(predictions)
    if not preds:
        raise ValueError("At least one prediction is required for ensembling")
    mean_fake = sum(p.fake_probability for p in preds) / len(preds)
    mean_fake = max(0.0, min(1.0, mean_fake))
    mean_real = 1.0 - mean_fake
    verdict = "Fake" if mean_fake >= threshold else "Real"
    return round(mean_fake, 4), round(mean_real, 4), verdict
