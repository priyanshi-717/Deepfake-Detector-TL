"""Local CPU face classification with the approved pretrained ViT."""

from .errors import ArtifactError, ClassifierError, InferenceError, ModelLoadError
from .inference import ClassificationResult, FaceClassifier

__all__ = [
    "ArtifactError",
    "ClassificationResult",
    "ClassifierError",
    "FaceClassifier",
    "InferenceError",
    "ModelLoadError",
]
