"""Stage 2: BGR-to-RGB conversion and MediaPipe Tasks face detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceDetector,
    FaceDetectorOptions,
    RunningMode,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "blaze_face_short_range.tflite"
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned face bounding box in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int
    confidence: float


def bgr_to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR uint8 frame to a contiguous RGB uint8 frame."""
    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 BGR frame, got shape {bgr_frame.shape}")
    return np.ascontiguousarray(cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB))


def ensure_face_detector_model(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Ensure the MediaPipe BlazeFace TFLite model exists locally, downloading if needed."""
    path = Path(model_path)
    if path.is_file() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".part")
    try:
        urlretrieve(model_url, tmp_path)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return path


class MediaPipeFaceDetector:
    """Wrapper around MediaPipe 1.x Tasks ``FaceDetector`` (IMAGE mode)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.5,
        auto_download: bool = True,
    ) -> None:
        if not 0.0 <= min_detection_confidence <= 1.0:
            raise ValueError(
                f"min_detection_confidence must be in [0, 1], got {min_detection_confidence}"
            )

        path = Path(model_path)
        if not path.is_file():
            if not auto_download:
                raise FileNotFoundError(
                    f"MediaPipe face detector model not found: {path}. "
                    "Pass auto_download=True or download blaze_face_short_range.tflite."
                )
            path = ensure_face_detector_model(path)

        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
        )
        self._model_path = path
        self._detector = FaceDetector.create_from_options(options)

    @property
    def model_path(self) -> Path:
        return self._model_path

    def detect_rgb(self, rgb_frame: np.ndarray) -> list[BoundingBox]:
        """Detect all faces in a single RGB uint8 frame.

        Returns an empty list when no faces are found, and one ``BoundingBox``
        per detected face in multi-face frames (sorted highest confidence first).
        """
        if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
            raise ValueError(f"Expected HxWx3 RGB frame, got shape {rgb_frame.shape}")

        frame_h, frame_w = rgb_frame.shape[:2]
        contiguous_rgb = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        result = self._detector.detect(mp_image)

        boxes: list[BoundingBox] = []
        for detection in result.detections or []:
            bbox = detection.bounding_box
            x1 = max(0, int(bbox.origin_x))
            y1 = max(0, int(bbox.origin_y))
            x2 = min(frame_w, int(bbox.origin_x + bbox.width))
            y2 = min(frame_h, int(bbox.origin_y + bbox.height))

            width = x2 - x1
            height = y2 - y1
            if width <= 0 or height <= 0:
                continue

            confidence = (
                float(detection.categories[0].score)
                if detection.categories and detection.categories[0].score is not None
                else 0.0
            )
            boxes.append(
                BoundingBox(
                    x=x1,
                    y=y1,
                    width=width,
                    height=height,
                    confidence=confidence,
                )
            )

        boxes.sort(key=lambda b: b.confidence, reverse=True)
        return boxes

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> MediaPipeFaceDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
