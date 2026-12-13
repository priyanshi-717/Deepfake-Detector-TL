import urllib.request
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision

from ..config import MODEL_DIR, MediaLimits

_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")


@dataclass
class Face:
    box: tuple
    score: float

    @property
    def area(self) -> int:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


def _model_path():
    p = MODEL_DIR / "blaze_face_short_range.tflite"
    if not p.exists():
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_URL, p)
    return p


class MediaPipeFaceDetector:
    """BlazeFace short-range: fast, tuned for faces within ~2 m (selfie-like framing)."""
    name = "blazeface"

    def __init__(self, lim: MediaLimits):
        self.lim = lim
        opts = vision.FaceDetectorOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(_model_path())),
            min_detection_confidence=lim.min_det_conf)
        self._det = vision.FaceDetector.create_from_options(opts)

    def detect(self, bgr: np.ndarray) -> list:
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        res = self._det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        h, w = bgr.shape[:2]
        faces = []
        for d in res.detections:
            b = d.bounding_box
            x0, y0 = max(b.origin_x, 0), max(b.origin_y, 0)
            x1, y1 = min(b.origin_x + b.width, w), min(b.origin_y + b.height, h)
            if min(x1 - x0, y1 - y0) >= self.lim.min_face_px:
                faces.append(Face((x0, y0, x1, y1), float(d.categories[0].score)))
        return sorted(faces, key=lambda f: -f.area)


def _yunet_path(dynamic: bool) -> str:
    """OpenCV 4.x runs the fixed-shape 2023mar export; 5.x needs the dynamic-shape 2026may export."""
    if not dynamic:
        return hf_hub_download("opencv/opencv_zoo", "models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
    try:
        return hf_hub_download("pollen-robotics/face_detection_yunet_2026may", "face_detection_yunet_2026may.onnx")
    except Exception:
        p = MODEL_DIR / "face_detection_yunet_2026may.onnx"
        if not p.exists():
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve("https://github.com/opencv/opencv_zoo/raw/main/models/"
                                       "face_detection_yunet/face_detection_yunet_2026may.onnx", p)
        return str(p)


class YuNetFaceDetector:
    """OpenCV YuNet (~233 kB ONNX from opencv_zoo): small, CPU-fast, handles small faces."""
    name = "yunet"

    def __init__(self, lim: MediaLimits):
        self.lim = lim
        path = _yunet_path(dynamic=int(cv2.__version__.split(".")[0]) >= 5)
        self._det = cv2.FaceDetectorYN.create(path, "", (320, 320), lim.min_det_conf, 0.3, 5000)

    def detect(self, bgr: np.ndarray) -> list:
        h, w = bgr.shape[:2]
        self._det.setInputSize((w, h))
        _, rows = self._det.detect(bgr)
        faces = []
        for r in (rows if rows is not None else []):
            x0, y0 = max(int(r[0]), 0), max(int(r[1]), 0)
            x1, y1 = min(int(r[0] + r[2]), w), min(int(r[1] + r[3]), h)
            if min(x1 - x0, y1 - y0) >= self.lim.min_face_px:
                faces.append(Face((x0, y0, x1, y1), float(r[-1])))
        return sorted(faces, key=lambda f: -f.area)


def crop_face(bgr: np.ndarray, box: tuple, margin: float, size: int, y_shift: float = 0.0) -> np.ndarray:
    """Square crop around the box (expanded by margin), shifted up by y_shift * face size."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - y_shift * side
    half = side * (1 + 2 * margin) / 2
    a, b, c, d = (int(round(v)) for v in (cx - half, cy - half, cx + half, cy + half))
    h, w = bgr.shape[:2]
    crop = bgr[max(b, 0):min(d, h), max(a, 0):min(c, w)]
    pad = (max(0, -b), max(0, d - h), max(0, -a), max(0, c - w))
    if any(pad):
        crop = cv2.copyMakeBorder(crop, *pad, cv2.BORDER_CONSTANT, value=0)
    interp = cv2.INTER_AREA if crop.shape[0] > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)