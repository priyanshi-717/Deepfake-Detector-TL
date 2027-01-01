"""Pre-trained Hugging Face deepfake classification wrappers."""

import os
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

DEFAULT_MODEL_ID = "dima806/deepfake_vs_real_image_detection"


def _resolve_label_indices(id2label: dict) -> tuple[int, int]:
    """Resolve (real_idx, fake_idx) dynamically from model.config.id2label."""
    label_to_idx = {str(name).lower(): int(idx) for idx, name in id2label.items()}
    real_idx = next((idx for name, idx in label_to_idx.items() if "real" in name), None)
    fake_idx = next((idx for name, idx in label_to_idx.items() if "fake" in name), None)
    if real_idx is None or fake_idx is None:
        raise ValueError(f"Could not find 'real'/'fake' labels in id2label={id2label}")
    return real_idx, fake_idx


class DeepfakeClassifier:
    """Wrapper around a Hugging Face image classification model for Real vs. Fake."""

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.real_idx, self.fake_idx = _resolve_label_indices(self.model.config.id2label)

    def predict(self, face_rgb: np.ndarray) -> dict:
        """Run inference on an RGB face image array and return probabilities & verdict."""
        if face_rgb is None or face_rgb.size == 0:
            raise ValueError("Input face_rgb image is empty.")

        pil_img = Image.fromarray(face_rgb.astype(np.uint8))
        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits[0]
            probs = torch.softmax(logits, dim=-1).cpu()

        p_real = float(probs[self.real_idx])
        p_fake = float(probs[self.fake_idx])
        verdict = "AI-Manipulated" if p_fake >= 0.5 else "Real"
        return {
            "model_id": self.model_id,
            "p_real": p_real,
            "p_fake": p_fake,
            "verdict": verdict,
        }

    def predict_proba(self, face_rgb: np.ndarray) -> float:
        """Return the probability that `face_rgb` is AI-Manipulated (fake)."""
        return self.predict(face_rgb)["p_fake"]


class EnsembleClassifier:
    """Average `p_fake` across multiple DeepfakeClassifier instances."""

    def __init__(self, classifiers: list[DeepfakeClassifier]) -> None:
        if not classifiers:
            raise ValueError("EnsembleClassifier requires at least one classifier.")
        self.classifiers = classifiers

    def predict(self, face_rgb: np.ndarray) -> dict:
        results = [clf.predict(face_rgb) for clf in self.classifiers]
        p_fake = float(np.mean([r["p_fake"] for r in results]))
        p_real = 1.0 - p_fake
        verdict = "AI-Manipulated" if p_fake >= 0.5 else "Real"
        return {
            "model_id": "ensemble(" + ", ".join(r["model_id"] for r in results) + ")",
            "p_real": p_real,
            "p_fake": p_fake,
            "verdict": verdict,
            "per_model": results,
        }
