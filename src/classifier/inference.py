"""Classify one RGB uint8 face crop with the pinned CPU ViT."""

from dataclasses import dataclass
from os import PathLike
from pathlib import Path

import numpy as np

from ..preprocessing.image_processor import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, RGBImage
from .artifacts import DEFAULT_ARTIFACT_DIR, FAKE_INDEX, IMAGE_SIZE, REAL_INDEX
from .errors import InferenceError
from .model import load_local_model


@dataclass(frozen=True)
class ClassificationResult:
    """Two-class softmax scores. Calibration has not been established."""

    real_score: float
    fake_score: float


def _validate_crop(crop: RGBImage) -> None:
    if not isinstance(crop, np.ndarray):
        raise TypeError("Face crop must be a NumPy array")
    if crop.ndim != 3 or crop.shape[2] != 3 or crop.dtype != np.uint8:
        raise ValueError("Face crop must be an HWC RGB uint8 array with three channels")
    height, width = crop.shape[:2]
    if not height or not width:
        raise ValueError("Face crop dimensions must be positive")
    if max(height, width) > MAX_IMAGE_DIMENSION or height * width > MAX_IMAGE_PIXELS:
        raise ValueError("Face crop dimensions exceed the preprocessing image limits")


class FaceClassifier:
    """Load the approved local CPU model once and reuse it across crops."""

    def __init__(self, artifact_dir: str | PathLike[str] = DEFAULT_ARTIFACT_DIR) -> None:
        self._model, self._processor = load_local_model(Path(artifact_dir))

    def classify(self, crop: RGBImage) -> ClassificationResult:
        """Return softmax scores using the shipped transform.

        The normalization used during training remains unresolved.
        """
        _validate_crop(crop)
        import torch

        try:
            with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
                pixels = self._processor(
                    images=crop, input_data_format="channels_last", return_tensors="pt"
                ).pixel_values
                if (
                    not isinstance(pixels, torch.Tensor)
                    or pixels.shape != (1, 3, IMAGE_SIZE, IMAGE_SIZE)
                    or pixels.dtype != torch.float32
                    or pixels.device.type != "cpu"
                    or not torch.isfinite(pixels).all()
                ):
                    raise InferenceError("Processor must return finite CPU FP32 pixels with shape (1,3,224,224)")
                logits = self._model(pixel_values=pixels).logits
                if (
                    not isinstance(logits, torch.Tensor)
                    or logits.shape != (1, 2)
                    or logits.dtype != torch.float32
                    or logits.device.type != "cpu"
                    or not torch.isfinite(logits).all()
                ):
                    raise InferenceError("Model must return finite CPU FP32 logits with shape (1,2)")
                scores = logits.softmax(dim=-1)
                if (
                    not torch.isfinite(scores).all()
                    or not ((scores >= 0) & (scores <= 1)).all()
                    or abs(scores.sum().item() - 1) > 1e-6
                ):
                    raise InferenceError("Model returned invalid softmax scores")
                return ClassificationResult(
                    real_score=scores[0, REAL_INDEX].item(),
                    fake_score=scores[0, FAKE_INDEX].item(),
                )
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError("Face crop processing or ViT inference failed") from exc
