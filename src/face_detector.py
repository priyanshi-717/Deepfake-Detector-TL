"""Face detection, padded cropping, and bounding-box visualization utilities."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import tempfile
from typing import IO
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageOps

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


def open_rgb_image(source: str | Path | IO[bytes] | Image.Image) -> Image.Image:
    """Open an image source, apply EXIF orientation, and convert to RGB."""
    if isinstance(source, Image.Image):
        return ImageOps.exif_transpose(source).convert("RGB")
    if isinstance(source, (str, Path)):
        with Image.open(source) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    img = Image.open(source)
    return ImageOps.exif_transpose(img).convert("RGB")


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


def _clamp_raw_box(
    raw_x1: int,
    raw_y1: int,
    raw_w: int,
    raw_h: int,
    image_width: int,
    image_height: int,
    confidence: float,
    min_face_size: int,
) -> FaceBox | None:
    """Clamp raw bounding box coordinates before shifting negative origins to zero."""
    x2 = min(image_width, raw_x1 + raw_w)
    y2 = min(image_height, raw_y1 + raw_h)
    x1 = max(0, raw_x1)
    y1 = max(0, raw_y1)
    if x2 - x1 >= min_face_size and y2 - y1 >= min_face_size:
        return FaceBox(x1=x1, y1=y1, x2=x2, y2=y2, confidence=round(confidence, 4))
    return None


def draw_face_annotations(
    image: Image.Image,
    annotations: list[tuple[FaceBox, str, tuple[int, int, int]]],
) -> Image.Image:
    """Draw bounding boxes and labels onto a copy of an RGB image."""
    canvas = np.asarray(image.convert("RGB")).copy()
    img_h, img_w = canvas.shape[:2]
    thickness = max(2, min(img_h, img_w) // 200)
    font_scale = max(0.5, min(img_h, img_w) / 900.0)

    for box, label, color_rgb in annotations:
        cv2.rectangle(canvas, (box.x1, box.y1), (box.x2, box.y2), color_rgb, thickness)
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        box_w = text_w + 10
        box_h = text_h + baseline + 6
        if box_w >= img_w:
            label_x1 = 0
            label_x2 = img_w
        else:
            label_x1 = max(0, min(box.x1, img_w - box_w))
            label_x2 = label_x1 + box_w
        label_y2 = max(box_h, min(box.y1, img_h))
        label_y1 = max(0, label_y2 - box_h)

        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), color_rgb, -1)
        cv2.putText(
            canvas,
            label,
            (label_x1 + 5, label_y2 - baseline - 3),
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
        self._mp_last_error: str | None = None
        self._haar_cascade = None

    def close(self) -> None:
        """Release underlying MediaPipe detector resources if initialized."""
        for attr in ("_mp_tasks_detector", "_mp_legacy_detector"):
            det = getattr(self, attr, None)
            if det is not None and hasattr(det, "close"):
                try:
                    det.close()
                except Exception:
                    pass
            setattr(self, attr, None)
        self._mp_init_attempted = False

    def __enter__(self) -> FaceExtractor:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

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

        tmp_path: Path | None = None
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(_MEDIAPIPE_MODEL_URL, timeout=10) as response:
                fd, tmp_name = tempfile.mkstemp(
                    dir=self.cache_dir,
                    prefix="blaze_face_",
                    suffix=".tmp",
                )
                tmp_path = Path(tmp_name)
                with os.fdopen(fd, "wb") as out_file:
                    shutil.copyfileobj(response, out_file)

            if tmp_path.stat().st_size > 0:
                os.replace(tmp_path, model_path)
                return model_path
            tmp_path.unlink(missing_ok=True)
            self._mp_last_error = "Downloaded MediaPipe model file was empty."
        except Exception as exc:
            self._mp_last_error = str(exc)
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
        return None

    def _ensure_mediapipe(self) -> bool:
        if self._mp_tasks_detector is not None or self._mp_legacy_detector is not None:
            return True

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
                    self._mp_init_attempted = True
                    self._mp_last_error = None
                    return True

            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                self._mp_legacy_detector = mp.solutions.face_detection.FaceDetection(
                    model_selection=1,
                    min_detection_confidence=self.min_confidence,
                )
                self._mp_init_attempted = True
                self._mp_last_error = None
                return True

            if self._mp_last_error is None:
                self._mp_last_error = "MediaPipe face detection API unavailable."
        except Exception as exc:
            self._mp_last_error = str(exc)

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
                box = _clamp_raw_box(
                    raw_x1=int(bbox.origin_x),
                    raw_y1=int(bbox.origin_y),
                    raw_w=int(bbox.width),
                    raw_h=int(bbox.height),
                    image_width=width,
                    image_height=height,
                    confidence=score,
                    min_face_size=self.min_face_size,
                )
                if box is not None:
                    boxes.append(box)
            return boxes

        if self._mp_legacy_detector is not None:
            result = self._mp_legacy_detector.process(rgb)
            for det in getattr(result, "detections", None) or []:
                rel = det.location_data.relative_bounding_box
                score = float(det.score[0]) if det.score else self.min_confidence
                box = _clamp_raw_box(
                    raw_x1=int(rel.xmin * width),
                    raw_y1=int(rel.ymin * height),
                    raw_w=int(rel.width * width),
                    raw_h=int(rel.height * height),
                    image_width=width,
                    image_height=height,
                    confidence=score,
                    min_face_size=self.min_face_size,
                )
                if box is not None:
                    boxes.append(box)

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
            box = _clamp_raw_box(
                raw_x1=int(x),
                raw_y1=int(y),
                raw_w=int(w),
                raw_h=int(h),
                image_width=width,
                image_height=height,
                confidence=0.85,
                min_face_size=self.min_face_size,
            )
            if box is not None:
                boxes.append(box)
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
