"""Face detection, padded cropping, and bounding-box visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import urllib.request

import cv2
import numpy as np
from PIL import Image

_MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "deepfake_detector"


@dataclass(frozen=True)
class FaceBox:
    """Pixel-space bounding box and detector confidence."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height


@dataclass(frozen=True)
class DetectedFace:
    """Detected face bounding box along with its padded RGB crop."""

    box: FaceBox
    padded_box: FaceBox
    crop: Image.Image
    backend: str


def expand_and_clamp_box(
    box: FaceBox,
    image_width: int,
    image_height: int,
    margin_ratio: float = 0.2,
) -> FaceBox:
    """Expand a face bounding box symmetrically while clamping to image bounds."""
    margin_x = int(round(box.width * margin_ratio))
    margin_y = int(round(box.height * margin_ratio))

    x1 = max(0, box.x1 - margin_x)
    y1 = max(0, box.y1 - margin_y)
    x2 = min(image_width, box.x2 + margin_x)
    y2 = min(image_height, box.y2 + margin_y)
    return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=box.confidence)


def draw_face_annotations(
    image: Image.Image,
    annotations: list[tuple[FaceBox, str, tuple[int, int, int]]],
) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of an RGB image."""
    canvas = np.asarray(image.convert("RGB")).copy()
    thickness = max(2, min(canvas.shape[:2]) // 200)
    font_scale = max(0.5, min(canvas.shape[:2]) / 900.0)

    for box, label, color_rgb in annotations:
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color_rgb, thickness)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y = max(text_h + 8, box.y1)
        cv2.rectangle(
            canvas,
            (box.x1, label_y - text_h - baseline - 6),
            (min(canvas.shape[1], box.x1 + text_w + 10), label_y),
            color_rgb,
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (box.x1 + 5, label_y - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return Image.fromarray(canvas)


class FaceExtractor:
    """Multi-backend face detector using MediaPipe with OpenCV Haar fallback."""

    def __init__(
        self,
        backend: str = "auto",
        min_confidence: float = 0.5,
        margin_ratio: float = 0.35,
        min_face_size: int = 32,
        cache_dir: Path | str = _DEFAULT_CACHE_DIR,
    ) -> None:
        if backend not in {"auto", "mediapipe", "haar"}:
            raise ValueError(f"Unsupported face detection backend: {backend}")
        self.backend = backend
        self.min_confidence = min_confidence
        self.margin_ratio = margin_ratio
        self.min_face_size = min_face_size
        self.cache_dir = Path(cache_dir)

        self._mp_tasks_detector = None
        self._mp_legacy_detector = None
        self._mp_init_attempted = False
        self._haar_cascade = None

    def _ensure_haar(self) -> cv2.CascadeClassifier:
        if self._haar_cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                raise RuntimeError(f"Failed to load OpenCV Haar cascade from {cascade_path}")
            self._haar_cascade = cascade
        return self._haar_cascade

    def _resolve_mediapipe_model(self) -> Path | None:
        model_path = self.cache_dir / "blaze_face_short_range.tflite"
        if model_path.exists() and model_path.stat().st_size > 0:
            return model_path
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(_MEDIAPIPE_MODEL_URL, model_path)
            if model_path.exists() and model_path.stat().st_size > 0:
                return model_path
        except Exception:
            if model_path.exists():
                model_path.unlink(missing_ok=True)
        return None

    def _ensure_mediapipe(self) -> bool:
        if self._mp_init_attempted:
            return self._mp_tasks_detector is not None or self._mp_legacy_detector is not None
        self._mp_init_attempted = True

        try:
            import mediapipe as mp

            if hasattr(mp, "tasks"):
                from mediapipe.tasks.python import BaseOptions
                from mediapipe.tasks.python import vision

                model_path = self._resolve_mediapipe_model()
                if model_path is not None:
                    options = vision.FaceDetectorOptions(
                        base_options=BaseOptions(model_asset_path=str(model_path)),
                        min_detection_confidence=self.min_confidence,
                    )
                    self._mp_tasks_detector = vision.FaceDetector.create_from_options(options)
                    return True

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_legacy_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self.min_confidence,
                )
                return True
        except Exception:
            return False

        return False

    def _detect_with_mediapipe(self, rgb: np.ndarray) -> list[FaceBox]:
        if not self._ensure_mediapipe():
            return []

        height, width = rgb.shape[:2]
        boxes: list[FaceBox] = []

        if self._mp_tasks_detector is not None:
            import mediapipe as mp

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._mp_tasks_detector.detect(mp_image)
            for det in getattr(result, "detections", []):
                bbox = det.bounding_box
                score = float(det.categories[0].score) if det.categories else self.min_confidence
                x1 = max(0, int(bbox.origin_x))
                y1 = max(0, int(bbox.origin_y))
                x2 = min(width, x1 + int(bbox.width))
                y2 = min(height, y1 + int(bbox.height))
                if x2 - x1 >= self.min_face_size and y2 - y1 >= self.min_face_size:
                    boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=round(score, 4)))
            return boxes

        if self._mp_legacy_detector is not None:
            result = self._mp_legacy_detector.process(rgb)
            for det in getattr(result, "detections", None) or []:
                rel = det.location_data.relative_bounding_box
                score = float(det.score[0]) if det.score else self.min_confidence
                x1 = max(0, int(rel.xmin * width))
                y1 = max(0, int(rel.ymin * height))
                x2 = min(width, x1 + int(rel.width * width))
                y2 = min(height, y1 + int(rel.height * height))
                if x2 - x1 >= self.min_face_size and y2 - y1 >= self.min_face_size:
                    boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=round(score, 4)))

        return boxes

    def _detect_with_haar(self, rgb: np.ndarray) -> list[FaceBox]:
        cascade = self._ensure_haar()
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        detections = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(self.min_face_size, self.min_face_size),
        )
        height, width = rgb.shape[:2]
        boxes: list[FaceBox] = []
        for x, y, w, h in detections:
            x1 = max(0, int(x))
            y1 = max(0, int(y))
            x2 = min(width, x1 + int(w))
            y2 = min(height, y1 + int(h))
            boxes.append(FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=0.85))
        return boxes

    def detect_faces(
        self,
        image: Image.Image,
        largest_only: bool = False,
        max_faces: int | None = None,
    ) -> list[DetectedFace]:
        """Detect faces in an image and return padded RGB face crops."""
        rgb_image = image.convert("RGB")
        rgb = np.asarray(rgb_image)
        height, width = rgb.shape[:2]

        used_backend = "haar"
        boxes: list[FaceBox] = []

        if self.backend in {"auto", "mediapipe"}:
            boxes = self._detect_with_mediapipe(rgb)
            if boxes:
                used_backend = "mediapipe"

        if not boxes and self.backend in {"auto", "haar"}:
            boxes = self._detect_with_haar(rgb)
            used_backend = "haar"

        boxes.sort(key=lambda b: b.area, reverse=True)
        if largest_only:
            boxes = boxes[:1]
        elif max_faces is not None and max_faces > 0:
            boxes = boxes[:max_faces]

        results: list[DetectedFace] = []
        for box in boxes:
            padded = expand_and_clamp_box(
                box,
                image_width=width,
                image_height=height,
                margin_ratio=self.margin_ratio,
            )
            crop = rgb_image.crop((padded.x1, padded.y1, padded.x2, padded.y2))
            results.append(
                DetectedFace(
                    box=box,
                    padded_box=padded,
                    crop=crop,
                    backend=used_backend,
                )
            )
        return results
