from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"
_MIN_FACE_SIZE = 40


def _ensure_model_file() -> Path:
    if not _MODEL_PATH.is_file():
        _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(_MODEL_URL, _MODEL_PATH)
    return _MODEL_PATH


@lru_cache(maxsize=1)
def _get_detector() -> vision.FaceDetector:
    model_bytes = _ensure_model_file().read_bytes()
    options = vision.FaceDetectorOptions(
        base_options=mp_tasks.BaseOptions(model_asset_buffer=model_bytes),
        min_detection_confidence=0.5,
    )
    return vision.FaceDetector.create_from_options(options)


def extract_faces(
    rgb_frame: np.ndarray,
    margin: float = 0.2,
    primary_only: bool = True,
    target_size: tuple[int, int] | None = (224, 224),
) -> list[np.ndarray]:
    """Detect faces in an RGB frame and return padded, optionally resized face crops."""
    if rgb_frame.size == 0:
        return []
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_frame.shape}")
    if target_size is not None and (target_size[0] <= 0 or target_size[1] <= 0):
        raise ValueError(f"target_size dimensions must be positive, got {target_size}")

    img_h, img_w, _ = rgb_frame.shape
    frame_uint8 = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_uint8)

    result = _get_detector().detect(mp_image)
    detections = result.detections
    if not detections:
        return []

    detections = sorted(
        detections,
        key=lambda d: d.bounding_box.width * d.bounding_box.height,
        reverse=True,
    )

    crops: list[np.ndarray] = []
    for detection in detections:
        bbox = detection.bounding_box
        if bbox.width < _MIN_FACE_SIZE or bbox.height < _MIN_FACE_SIZE:
            continue

        pad_x = int(bbox.width * margin)
        pad_y = int(bbox.height * margin)

        x1 = max(0, bbox.origin_x - pad_x)
        y1 = max(0, bbox.origin_y - pad_y)
        x2 = min(img_w, bbox.origin_x + bbox.width + pad_x)
        y2 = min(img_h, bbox.origin_y + bbox.height + pad_y)

        if x2 > x1 and y2 > y1:
            crop = frame_uint8[y1:y2, x1:x2].copy()
            if target_size is not None:
                interp = cv2.INTER_AREA if crop.shape[0] > target_size[1] else cv2.INTER_LINEAR
                crop = cv2.resize(crop, target_size, interpolation=interp)
            crops.append(crop)
            if primary_only:
                break

    return crops
