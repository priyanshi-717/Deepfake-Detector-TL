"""Week 1: Media loading, frame sampling, face detection, and preprocessing."""

from src.classifier import (
    AVAILABLE_MODELS,
    DEFAULT_MODEL_NAME,
    ClassificationResult,
    DeepfakeClassifier,
    FacePrediction,
)
from src.face_detector import (
    DEFAULT_MODEL_PATH,
    DEFAULT_MODEL_URL,
    BoundingBox,
    MediaPipeFaceDetector,
    bgr_to_rgb,
    ensure_face_detector_model,
)
from src.frame_sampler import (
    IMAGE_EXTENSIONS,
    VIDEO_EXTENSIONS,
    SampledFrame,
    load_image,
    load_media_frames,
    sample_video_frames,
)
from src.pipeline import (
    DetectedFace,
    PipelineResult,
    extract_faces_from_media,
    save_face_crops,
    save_preview_grid,
)
from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    crop_face,
    expand_and_clamp_box,
    face_to_tensor,
    faces_to_batch_tensor,
    resize_face,
)

__all__ = [
    "AVAILABLE_MODELS",
    "BoundingBox",
    "ClassificationResult",
    "DEFAULT_MODEL_NAME",
    "DeepfakeClassifier",
    "DetectedFace",
    "FacePrediction",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_MODEL_URL",
    "IMAGE_EXTENSIONS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "MediaPipeFaceDetector",
    "PipelineResult",
    "SampledFrame",
    "VIDEO_EXTENSIONS",
    "bgr_to_rgb",
    "crop_face",
    "ensure_face_detector_model",
    "expand_and_clamp_box",
    "extract_faces_from_media",
    "face_to_tensor",
    "faces_to_batch_tensor",
    "load_image",
    "load_media_frames",
    "resize_face",
    "sample_video_frames",
    "save_face_crops",
    "save_preview_grid",
]
