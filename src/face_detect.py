"""MediaPipe face detection, bounding-box drawing, and safe face cropping."""

from pathlib import Path
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BLAZEFACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"


def ensure_face_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the BlazeFace TFLite model if it is not already cached locally."""
    model_path = Path(model_path)
    if not model_path.exists():
        model_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BLAZEFACE_URL, str(model_path))
    return model_path


def create_face_detector(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    min_confidence: float = 0.6,
) -> vision.FaceDetector:
    """Create a MediaPipe Tasks FaceDetector instance."""
    resolved_model = ensure_face_model(model_path)
    base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def detect_faces(
    frame_bgr: np.ndarray,
    detector: vision.FaceDetector,
) -> list[tuple[int, int, int, int, float]]:
    """Detect faces in a BGR image and return [(x, y, w, h, score), ...]."""
    if frame_bgr is None or frame_bgr.size == 0:
        return []

    h, w = frame_bgr.shape[:2]
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    result = detector.detect(mp_image)

    detections: list[tuple[int, int, int, int, float]] = []
    for det in result.detections:
        bbox = det.bounding_box
        x1 = max(0, int(bbox.origin_x))
        y1 = max(0, int(bbox.origin_y))
        x2 = min(w, int(bbox.origin_x + bbox.width))
        y2 = min(h, int(bbox.origin_y + bbox.height))
        bw, bh = x2 - x1, y2 - y1
        if bw > 0 and bh > 0:
            score = float(det.categories[0].score) if det.categories else 0.0
            detections.append((x1, y1, bw, bh, score))

    return detections


def select_largest_face(
    detections: list[tuple[int, int, int, int, float]],
) -> tuple[int, int, int, int, float] | None:
    """Return the detection with the largest bounding-box area, or None."""
    if not detections:
        return None
    return max(detections, key=lambda d: d[2] * d[3])


def crop_face(
    frame_bgr: np.ndarray,
    box: tuple[int, int, int, int],
    margin: float = 0.25,
    size: int = 224,
) -> np.ndarray | None:
    """Crop a square region around `box` with `margin`, pad if near edges, and resize."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = box[:4]
    if bw <= 0 or bh <= 0:
        return None

    side = int(max(bw, bh) * (1.0 + margin))
    if side <= 0:
        return None

    cx, cy = x + bw // 2, y + bh // 2
    x1 = cx - side // 2
    y1 = cy - side // 2
    x2 = x1 + side
    y2 = y1 + side

    # Pad with black borders if the square crop extends outside the frame
    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w)
    pad_bottom = max(0, y2 - h)

    crop = frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
    if crop.size == 0:
        return None

    if pad_left or pad_top or pad_right or pad_bottom:
        crop = cv2.copyMakeBorder(
            crop, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
        )

    return cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)


def draw_face_boxes(
    frame_bgr: np.ndarray,
    detections: list[tuple[int, int, int, int, float]],
) -> np.ndarray:
    """Return a copy of `frame_bgr` with bounding boxes and confidence scores drawn."""
    annotated = frame_bgr.copy()
    for x, y, bw, bh, score in detections:
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), (0, 220, 0), 2)
        label = f"face {score:.2f}"
        cv2.putText(
            annotated,
            label,
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 0),
            2,
        )
    return annotated
