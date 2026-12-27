import re
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

_FAKE_KEYWORDS = ("fake", "deepfake", "manipulated")
_REAL_KEYWORDS = ("real", "realism", "authentic")


def _resolve_label_indices(id2label: dict[Any, str]) -> tuple[int, int]:
    fake_idx: int | None = None
    real_idx: int | None = None

    for raw_idx, label in id2label.items():
        idx = int(raw_idx)
        name = str(label).lower()
        tokens = set(re.split(r"[^a-z0-9]+", name))

        if fake_idx is None and (any(k in name for k in _FAKE_KEYWORDS) or "ai" in tokens):
            fake_idx = idx
        elif real_idx is None and any(k in name for k in _REAL_KEYWORDS):
            real_idx = idx

    if fake_idx is None or real_idx is None or fake_idx == real_idx:
        raise ValueError(f"Could not resolve fake/real labels from id2label: {id2label}")

    return fake_idx, real_idx


class DeepfakeDetector:
    """Wrapper around a HuggingFace image classifier for deepfake detection."""

    def __init__(
        self,
        model_name: str = "dima806/deepfake_vs_real_image_detection",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        self.fake_idx, self.real_idx = _resolve_label_indices(self.model.config.id2label)

    @staticmethod
    def _to_pil(rgb_crop: np.ndarray) -> Image.Image:
        if rgb_crop.ndim != 3 or rgb_crop.shape[2] != 3:
            raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_crop.shape}")
        return Image.fromarray(np.asarray(rgb_crop, dtype=np.uint8), mode="RGB")

    def predict_batch(self, rgb_crops: list[np.ndarray]) -> list[dict[str, Any]]:
        """Run inference on a list of RGB face crops."""
        if not rgb_crops:
            return []

        images = [self._to_pil(crop) for crop in rgb_crops]
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.inference_mode():
            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)

        results: list[dict[str, Any]] = []
        for row in probs.tolist():
            fake_prob = round(float(row[self.fake_idx]), 4)
            real_prob = round(float(row[self.real_idx]), 4)
            label = "Fake" if fake_prob >= real_prob else "Real"
            results.append(
                {
                    "label": label,
                    "fake_prob": fake_prob,
                    "real_prob": real_prob,
                    "confidence": round(max(fake_prob, real_prob), 4),
                }
            )
        return results

    def predict_face(self, rgb_crop: np.ndarray) -> dict[str, Any]:
        """Run inference on a single RGB face crop."""
        return self.predict_batch([rgb_crop])[0]
