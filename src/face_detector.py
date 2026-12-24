"""Face detection utilities using the MediaPipe Tasks FaceDetector API."""

import atexit
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_FILENAME = "blaze_face_short_range.tflite"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / MODEL_FILENAME
FALLBACK_MODEL_PATH = PROJECT_ROOT / MODEL_FILENAME

# Cache a single FaceDetector instance so the TFLite model is loaded once and reused.
_detector: vision.FaceDetector | None = None
_detector_config: tuple[Path, float] | None = None


def _resolve_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve and validate the BlazeFace short-range model file path.

    Checks an explicit path if provided, otherwise looks in the standard project
    locations (`models/blaze_face_short_range.tflite` and project root).
    """
    if model_path is not None:
        candidate = Path(model_path).expanduser().resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(
            f"Face detector model file not found at: {candidate}. "
            f"Place '{MODEL_FILENAME}' at '{DEFAULT_MODEL_PATH}' or pass a valid model_path."
        )

    for candidate in (DEFAULT_MODEL_PATH, FALLBACK_MODEL_PATH):
        if candidate.is_file():
            return candidate

    raise FileNotFoundError(
        f"BlazeFace short-range model '{MODEL_FILENAME}' was not found. "
        f"Please place '{MODEL_FILENAME}' in '{DEFAULT_MODEL_PATH}' "
        f"(or '{FALLBACK_MODEL_PATH}') before calling detect_faces()."
    )


def _close_detector() -> None:
    """Release the cached FaceDetector instance if one is open."""
    global _detector, _detector_config
    if _detector is not None:
        _detector.close()
        _detector = None
        _detector_config = None


atexit.register(_close_detector)


def _get_detector(
    model_path: str | Path | None = None,
    min_detection_confidence: float = 0.3,
) -> vision.FaceDetector:
    """Return a cached MediaPipe FaceDetector instance, initializing it once."""
    global _detector, _detector_config

    if not 0.0 <= min_detection_confidence <= 1.0:
        raise ValueError("min_detection_confidence must be between 0.0 and 1.0.")

    resolved_path = _resolve_model_path(model_path)
    requested_config = (resolved_path, float(min_detection_confidence))

    if _detector is not None and _detector_config == requested_config:
        return _detector

    # Close any previous detector if the caller requested a different model or threshold.
    _close_detector()

    base_options = mp_python.BaseOptions(model_asset_path=str(resolved_path))
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=min_detection_confidence,
    )
    _detector = vision.FaceDetector.create_from_options(options)
    _detector_config = requested_config
    return _detector


def detect_faces(
    image: np.ndarray,
    model_path: str | Path | None = None,
    min_detection_confidence: float = 0.3,
) -> list[dict[str, int]]:
    """Detect faces in an OpenCV BGR image using MediaPipe Tasks FaceDetector.

    Args:
        image: Input image as a NumPy array in BGR color order with shape
            `(height, width, 3)` and dtype `uint8`.
        model_path: Optional path to the `.tflite` face detection model.
            When omitted, looks for `models/blaze_face_short_range.tflite`
            (or `blaze_face_short_range.tflite` in the project root).
        min_detection_confidence: Minimum confidence score `[0.0, 1.0]` for a
            face detection to be considered valid. Defaults to `0.3`.

    Returns:
        A list of bounding box dictionaries for all detected faces, each with
        integer keys `"x"`, `"y"`, `"width"`, and `"height"` in pixel coordinates.
        Returns an empty list if no faces are detected.

    Raises:
        TypeError: If `image` is not a NumPy `ndarray`.
        ValueError: If `image` is empty, not a 3-channel `uint8` BGR image, or
            `min_detection_confidence` is outside `[0.0, 1.0]`.
        FileNotFoundError: If the BlazeFace model file is missing.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy ndarray in BGR format.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "image must be a 3-channel BGR image with shape (height, width, 3)."
        )
    if image.dtype != np.uint8:
        raise ValueError("image must have dtype uint8.")

    detector = _get_detector(
        model_path=model_path,
        min_detection_confidence=min_detection_confidence,
    )

    # MediaPipe ImageFormat.SRGB expects RGB channel order.
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

    result = detector.detect(mp_image)
    if not result.detections:
        return []

    bounding_boxes: list[dict[str, int]] = []
    for detection in result.detections:
        bbox = detection.bounding_box
        bounding_boxes.append(
            {
                "x": int(bbox.origin_x),
                "y": int(bbox.origin_y),
                "width": int(bbox.width),
                "height": int(bbox.height),
            }
        )

    return bounding_boxes
