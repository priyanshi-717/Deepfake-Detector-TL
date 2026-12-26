"""Core modules for face extraction, deepfake classification, and video analysis."""

from src.detector import DeepfakeDetector, ModelConfig, MODEL_REGISTRY
from src.face_detector import DetectedFace, FaceExtractor
from src.pipeline import DeepfakeAnalyzer, ImageAnalysisResult, VideoAnalysisResult

__all__ = [
    "DeepfakeAnalyzer",
    "DeepfakeDetector",
    "DetectedFace",
    "FaceExtractor",
    "ImageAnalysisResult",
    "MODEL_REGISTRY",
    "ModelConfig",
    "VideoAnalysisResult",
]
