"""CPU face detection with a reusable OpenCV YuNet model."""

from dataclasses import dataclass
from math import ceil, floor, isfinite
from numbers import Real
from os import PathLike
from pathlib import Path

import cv2
import numpy as np

from .image_processor import MAX_IMAGE_DIMENSION, MAX_IMAGE_PIXELS, RGBImage

DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "yunet" / "face_detection_yunet_2023mar.onnx"
)
BoundingBox = tuple[int, int, int, int]


class FaceDetectionError(RuntimeError):
    """YuNet could not load, run, or return valid numeric output."""


@dataclass(frozen=True)
class FaceDetection:
    """Original image pixel box in xyxy order with exclusive right and bottom."""

    box: BoundingBox
    score: float


def _validate_rgb(image: RGBImage) -> tuple[int, int]:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("image must be an HWC RGB uint8 array with three channels")
    height, width = image.shape[:2]
    if not height or not width:
        raise ValueError("image dimensions must be positive")
    if max(height, width) > MAX_IMAGE_DIMENSION or height * width > MAX_IMAGE_PIXELS:
        raise ValueError("image dimensions exceed the Phase 1 image limits")
    return width, height


def _validate_fraction(value: float, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be a number between 0 and 1")


def _clip_box(box: BoundingBox, width: int, height: int) -> BoundingBox:
    left, top, right, bottom = box
    return max(0, left), max(0, top), min(width, right), min(height, bottom)


class FaceDetector:
    """Loads YuNet once. Use one instance per thread or serialize calls.

    Each call updates the OpenCV object's input size and runs inference.
    """

    def __init__(
        self,
        model_path: str | PathLike[str] = DEFAULT_MODEL_PATH,
        *,
        score_threshold: float = 0.85,
        nms_threshold: float = 0.30,
        max_input_side: int = 640,
        max_faces: int = 10,
    ) -> None:
        _validate_fraction(score_threshold, "score_threshold")
        _validate_fraction(nms_threshold, "nms_threshold")
        if type(max_input_side) is not int or not 1 <= max_input_side <= MAX_IMAGE_DIMENSION:
            raise ValueError(f"max_input_side must be an integer between 1 and {MAX_IMAGE_DIMENSION}")
        if type(max_faces) is not int or max_faces < 1:
            raise ValueError("max_faces must be a positive integer")
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"YuNet model missing: {path}. Run scripts/setup_yunet.py")
        self._score_threshold = float(np.float32(score_threshold))
        self._max_input_side = max_input_side
        self._max_faces = max_faces
        try:
            self._backend = cv2.FaceDetectorYN.create(
                str(path), "", (320, 320), float(score_threshold), float(nms_threshold),
                5000, cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU,
            )
        except cv2.error as exc:
            raise FaceDetectionError(f"Could not load YuNet model: {path}") from exc

    def detect(self, image: RGBImage) -> tuple[FaceDetection, ...]:
        """Return retained detections sorted by descending score, then box."""
        width, height = _validate_rgb(image)
        scale = min(1.0, self._max_input_side / max(width, height))
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        try:
            if (width, height) != (resized_width, resized_height):
                image = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_AREA)
            bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            self._backend.setInputSize((resized_width, resized_height))
            status, rows = self._backend.detect(bgr)
        except cv2.error as exc:
            raise FaceDetectionError("OpenCV YuNet inference failed") from exc
        if status != 1:
            raise FaceDetectionError(f"Unexpected YuNet inference status: {status}")
        if rows is None:
            return ()
        if (
            not isinstance(rows, np.ndarray)
            or rows.ndim != 2
            or rows.shape[1] != 15
            or rows.dtype.kind not in "fiu"
            or not np.isfinite(rows).all()
        ):
            raise FaceDetectionError("YuNet output must be a finite numeric array with 15 columns")

        scale_x, scale_y = width / resized_width, height / resized_height
        detections = []
        for row in rows:
            x, y, box_width, box_height = map(float, row[:4])
            score = float(row[14])
            if not 0 <= score <= 1:
                raise FaceDetectionError("YuNet confidence is outside [0, 1]")
            if score < self._score_threshold or box_width <= 0 or box_height <= 0:
                continue
            left, top = x * scale_x, y * scale_y
            right, bottom = (x + box_width) * scale_x, (y + box_height) * scale_y
            if not all(map(isfinite, (left, top, right, bottom))):
                raise FaceDetectionError("YuNet coordinates overflowed during resizing")
            box = _clip_box((floor(left), floor(top), ceil(right), ceil(bottom)), width, height)
            if box[0] < box[2] and box[1] < box[3]:
                detections.append(FaceDetection(box, score))
        detections.sort(key=lambda detection: (-detection.score, detection.box))
        return tuple(detections[:self._max_faces])
