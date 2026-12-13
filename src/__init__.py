"""Core modules for the Explainable Deepfake Detector pipeline."""

from src.face_extractor import (
    BLAZE_FACE_MODEL_URL,
    DEFAULT_MODEL_CACHE_DIR,
    ExtractedFace,
    MediaPipeFaceExtractor,
    clamp_and_pad_bbox,
    compute_laplacian_sharpness,
    ensure_face_detector_model,
)

__all__ = [
    "BLAZE_FACE_MODEL_URL",
    "DEFAULT_MODEL_CACHE_DIR",
    "ExtractedFace",
    "MediaPipeFaceExtractor",
    "clamp_and_pad_bbox",
    "compute_laplacian_sharpness",
    "ensure_face_detector_model",
]
