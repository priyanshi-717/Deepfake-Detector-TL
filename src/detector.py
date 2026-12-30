"""Pre-trained Hugging Face deepfake image classifier wrapper.

Default model: `prithivMLmods/Deep-Fake-Detector-v2-Model`
  - Architecture: Vision Transformer (`google/vit-base-patch16-224-in21k` fine-tuned)
  - Input: RGB image resized to 224x224
  - Output labels: `Realism` vs `Deepfake` (normalized to `Real` / `AI-Manipulated`)

Note: Scores reflect model confidence on the fine-tuned dataset distribution and
should NOT be treated as a definitive forensic guarantee.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Union

import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"

ImageInput = Union[Image.Image, np.ndarray, str, Path]


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _to_pil_rgb(image: ImageInput) -> Image.Image:
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        return Image.open(path).convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB array, got shape {image.shape}.")
        return Image.fromarray(image.astype(np.uint8), mode="RGB")
    raise TypeError(f"Unsupported image type: {type(image)}")


def _is_fake_label(label_name: str) -> bool:
    name = label_name.strip().lower()
    fake_keywords = ("fake", "deepfake", "synthetic", "ai", "manipulated", "generated", "spoof")
    return any(k in name for k in fake_keywords)


@dataclass
class PredictionResult:
    """Structured inference output for a single image or face crop."""

    label: str  # "Real" or "AI-Manipulated"
    raw_label: str  # Original label string from model.config.id2label
    real_score: float  # Softmax probability for the real class (0..1)
    fake_score: float  # Softmax probability for the fake class (0..1)
    confidence: float  # Probability of the predicted class (0..1)
    probabilities: Dict[str, float]  # Mapping raw_label -> probability
    logits: Dict[str, float]  # Mapping raw_label -> raw logit
    model_id: str


class DeepfakeDetector:
    """Loads and runs a Hugging Face ViT-based deepfake detection model."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = torch.device(device) if device is not None else get_device()
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

        # Inspect id2label dynamically rather than hardcoding class indices.
        self.id2label: Dict[int, str] = {
            int(k): str(v) for k, v in self.model.config.id2label.items()
        }
        self._fake_indices = [idx for idx, name in self.id2label.items() if _is_fake_label(name)]
        self._real_indices = [idx for idx in self.id2label.keys() if idx not in self._fake_indices]
        if not self._fake_indices or not self._real_indices:
            raise ValueError(
                f"Could not infer Real vs Fake classes from id2label={self.id2label}. "
                "Please choose a binary Real/Fake image classification model."
            )

    def _build_result(self, logits_row: torch.Tensor) -> PredictionResult:
        probs_row = torch.softmax(logits_row, dim=-1)
        probs_map = {
            self.id2label[idx]: float(probs_row[idx].item()) for idx in sorted(self.id2label.keys())
        }
        logits_map = {
            self.id2label[idx]: float(logits_row[idx].item()) for idx in sorted(self.id2label.keys())
        }

        fake_score = float(sum(probs_row[idx].item() for idx in self._fake_indices))
        real_score = float(sum(probs_row[idx].item() for idx in self._real_indices))

        pred_idx = int(torch.argmax(probs_row).item())
        raw_label = self.id2label[pred_idx]
        if fake_score >= real_score:
            label = "AI-Manipulated"
            confidence = fake_score
        else:
            label = "Real"
            confidence = real_score

        return PredictionResult(
            label=label,
            raw_label=raw_label,
            real_score=real_score,
            fake_score=fake_score,
            confidence=confidence,
            probabilities=probs_map,
            logits=logits_map,
            model_id=self.model_id,
        )

    @torch.inference_mode()
    def predict(self, image: ImageInput) -> PredictionResult:
        """Run inference on a single RGB image (PIL, RGB numpy array, or file path)."""
        pil_img = _to_pil_rgb(image)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        return self._build_result(outputs.logits[0].detach().cpu())

    @torch.inference_mode()
    def predict_batch(self, images: Sequence[ImageInput]) -> List[PredictionResult]:
        """Run batched inference across multiple RGB images."""
        if not images:
            return []
        pil_images = [_to_pil_rgb(img) for img in images]
        inputs = self.processor(images=pil_images, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        logits_cpu = outputs.logits.detach().cpu()
        return [self._build_result(logits_cpu[i]) for i in range(logits_cpu.shape[0])]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-trained deepfake detector on an image.")
    parser.add_argument("--image", type=str, default="data/sample.jpg")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    args = parser.parse_args()

    detector = DeepfakeDetector(model_id=args.model_id)
    print(f"Loaded model: {detector.model_id} on {detector.device}")
    print(f"Model labels: {detector.id2label}")

    res = detector.predict(args.image)
    print(f"Prediction: {res.label} (raw='{res.raw_label}', confidence={res.confidence:.2%})")
    print(f"  Real score:           {res.real_score:.2%}")
    print(f"  AI-Manipulated score: {res.fake_score:.2%}")
    print(f"  Raw logits:           { {k: round(v, 4) for k, v in res.logits.items()} }")


if __name__ == "__main__":
    main()
