"""
Pre-trained deepfake classification module using PyTorch and HuggingFace Transformers.
"""

from typing import Dict, List

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification


# Registry of supported lightweight, public HuggingFace deepfake models
MODEL_REGISTRY: Dict[str, Dict[str, str]] = {
    "tamarillo-small": {
        "name": "Tamarillo Forensics Guard Small (GenAI + Recompression)",
        "repo_id": "Tamarillo/ai-image-forensics-guard-small",
    },
    "ateeqq-ai": {
        "name": "Ateeqq SigLIP2 (AI vs Human)",
        "repo_id": "Ateeqq/ai-vs-human-image-detector",
    },
    "siglip2": {
        "name": "SigLIP2 Deepfake Detector (Face-Swap Specialist)",
        "repo_id": "prithivMLmods/Deepfake-Detect-Siglip2",
    },
    "vit-v2": {
        "name": "ViT Deepfake Detector v2 (Week 2 Baseline)",
        "repo_id": "prithivMLmods/Deep-Fake-Detector-v2-Model",
    },
    "vit-dima": {
        "name": "ViT Deepfake vs Real (dima806 — Week 2 Baseline)",
        "repo_id": "dima806/deepfake_vs_real_image_detection",
    },
}

FAKE_KEYWORDS = ("fake", "deepfake", "artificial", "ai", "spoof", "manipulated", "synthetic")
REAL_KEYWORDS = ("real", "realism", "authentic", "human", "hum", "original")


class DeepfakeDetector:
    """Runs Real vs. Fake inference on cropped PIL face images."""

    def __init__(self, model_key: str = "vit-v2") -> None:
        if model_key not in MODEL_REGISTRY:
            valid = ", ".join(MODEL_REGISTRY.keys())
            raise ValueError(f"Unknown model_key '{model_key}'. Choose from: {valid}")

        self.model_key = model_key
        self.model_name = MODEL_REGISTRY[model_key]["name"]
        self.repo_id = MODEL_REGISTRY[model_key]["repo_id"]

        # Automatically use GPU on Google Colab/Kaggle, or CPU on your laptop
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Auto-downloads model weights into the local HuggingFace cache (never into Git)
        self.processor = AutoImageProcessor.from_pretrained(self.repo_id)
        self.model = AutoModelForImageClassification.from_pretrained(self.repo_id)
        self.model.to(self.device)
        self.model.eval()  # Inference mode: disables dropout for deterministic results

        self.fake_idx, self.real_idx = self._resolve_label_indices()

    def _resolve_label_indices(self) -> tuple[int, int]:
        """Map the model's custom id2label names to canonical (fake_idx, real_idx)."""
        fake_idx = None
        real_idx = None

        for idx, raw_label in self.model.config.id2label.items():
            label_lower = str(raw_label).lower()
            if any(word in label_lower for word in FAKE_KEYWORDS):
                fake_idx = int(idx)
            elif any(word in label_lower for word in REAL_KEYWORDS):
                real_idx = int(idx)

        if fake_idx is None or real_idx is None:
            raise RuntimeError(
                f"Could not map labels for {self.repo_id}: {self.model.config.id2label}"
            )
        return fake_idx, real_idx

    def predict_face(self, face_image: Image.Image) -> Dict:
        """
        Classify a single cropped PIL face image as Real or Fake.

        Returns:
            {
                "label": "Real" | "Fake",
                "confidence": float (0.0 to 1.0),
                "real_prob": float,
                "fake_prob": float,
                "model_key": str,
                "model_name": str,
            }
        """
        rgb_image = face_image.convert("RGB")

        # 1. Resize (224x224) + normalize into PyTorch tensors
        inputs = self.processor(images=rgb_image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # 2. Forward pass without tracking gradients (faster + saves RAM)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0]

        fake_prob = float(probs[self.fake_idx].item())
        real_prob = float(probs[self.real_idx].item())

        if fake_prob >= real_prob:
            label = "Fake"
            confidence = fake_prob
        else:
            label = "Real"
            confidence = real_prob

        return {
            "label": label,
            "confidence": round(confidence, 4),
            "real_prob": round(real_prob, 4),
            "fake_prob": round(fake_prob, 4),
            "model_key": self.model_key,
            "model_name": self.model_name,
        }

    def predict_batch(self, face_images: List[Image.Image]) -> List[Dict]:
        """Classify multiple cropped face images sequentially."""
        return [self.predict_face(img) for img in face_images]