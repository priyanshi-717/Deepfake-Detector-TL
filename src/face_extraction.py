"""Detect and crop faces from images.
  1. MediaPipe Tasks face detector (current API; downloads a small model once)
  2. MediaPipe legacy `solutions` API (older MediaPipe versions)
  3. OpenCV Haar cascade (older OpenCV versions ship the file)
  4. OpenCV YuNet (downloads a small ONNX model once)
"""
import os
import urllib.request

import cv2
import numpy as np

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "deepfake_detector")
BLAZEFACE_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                 "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")

_cache = {}          # loaded detector objects
_working_backend = None


def _download(url, filename):
    """Download a model file once into ~/.cache and return its path."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, filename)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        urllib.request.urlretrieve(url, path)
    return path


# ---------------------------------------------------------------- backends
def _detect_mediapipe_tasks(image_bgr):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    if "mp_tasks" not in _cache:
        model_path = os.environ.get("FACE_MODEL_PATH") or _download(BLAZEFACE_URL, "blaze_face_short_range.tflite")
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            min_detection_confidence=0.5,
        )
        _cache["mp_tasks"] = vision.FaceDetector.create_from_options(options)

    rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    result = _cache["mp_tasks"].detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    h, w = image_bgr.shape[:2]
    faces = []
    for det in result.detections:
        bb = det.bounding_box
        x, y = max(int(bb.origin_x), 0), max(int(bb.origin_y), 0)
        bw, bh = min(int(bb.width), w - x), min(int(bb.height), h - y)
        if bw > 0 and bh > 0:
            faces.append({"box": (x, y, bw, bh), "score": float(det.categories[0].score)})
    return faces


def _detect_mediapipe_legacy(image_bgr):
    import mediapipe as mp

    if "mp_legacy" not in _cache:
        _cache["mp_legacy"] = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=0.5
        )
    h, w = image_bgr.shape[:2]
    results = _cache["mp_legacy"].process(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    faces = []
    for det in results.detections or []:
        bb = det.location_data.relative_bounding_box
        x, y = max(int(bb.xmin * w), 0), max(int(bb.ymin * h), 0)
        bw, bh = int(bb.width * w), int(bb.height * h)
        if bw > 0 and bh > 0:
            faces.append({"box": (x, y, bw, bh), "score": float(det.score[0])})
    return faces


def _detect_haar(image_bgr):
    if "haar" not in _cache:
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        cascade = cv2.CascadeClassifier(path)
        if cascade.empty():
            raise RuntimeError("Haar cascade file not available in this OpenCV build")
        _cache["haar"] = cascade
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    boxes = _cache["haar"].detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [{"box": tuple(int(v) for v in b), "score": 1.0} for b in boxes]


def _detect_yunet(image_bgr):
    if "yunet" not in _cache:
        model_path = _download(YUNET_URL, "face_detection_yunet_2023mar.onnx")
        _cache["yunet"] = cv2.FaceDetectorYN.create(model_path, "", (320, 320), 0.6, 0.3, 5000)
    h, w = image_bgr.shape[:2]
    det = _cache["yunet"]
    det.setInputSize((w, h))
    _, found = det.detect(image_bgr)
    faces = []
    for row in (found if found is not None else []):
        x, y, bw, bh = [int(v) for v in row[:4]]
        x, y = max(x, 0), max(y, 0)
        bw, bh = min(bw, w - x), min(bh, h - y)
        if bw > 0 and bh > 0:
            faces.append({"box": (x, y, bw, bh), "score": float(row[-1])})
    return faces


_BACKENDS = {
    "mediapipe-tasks": _detect_mediapipe_tasks,
    "mediapipe-legacy": _detect_mediapipe_legacy,
    "opencv-haar": _detect_haar,
    "opencv-yunet": _detect_yunet,
}


# ---------------------------------------------------------------- public API
def active_backend():
    """Name of the face detector that worked most recently (None before first use)."""
    return _working_backend


def detect_faces(image_bgr):
    """Return a list of {'box': (x, y, w, h), 'score': float}, largest face first."""
    global _working_backend
    order = ([_working_backend] if _working_backend else []) + \
            [n for n in _BACKENDS if n != _working_backend]
    errors = []
    for name in order:
        try:
            faces = _BACKENDS[name](image_bgr)
        except Exception as e:  # this detector is unavailable; try the next one
            errors.append(f"{name}: {type(e).__name__}: {e}")
            continue
        _working_backend = name
        return sorted(faces, key=lambda f: f["box"][2] * f["box"][3], reverse=True)
    raise RuntimeError("No face detector could be loaded.\n  " + "\n  ".join(errors) +
                       "\nCheck your internet connection (a small model is downloaded once) "
                       "or set FACE_MODEL_PATH to a local .tflite face-detector file.")


def crop_face(image_bgr, box, margin=0.2):
    """Crop a face with some extra margin around it."""
    h, w = image_bgr.shape[:2]
    x, y, bw, bh = box
    dx, dy = int(bw * margin), int(bh * margin)
    x1, y1 = max(x - dx, 0), max(y - dy, 0)
    x2, y2 = min(x + bw + dx, w), min(y + bh + dy, h)
    return image_bgr[y1:y2, x1:x2]


def extract_faces(image_bgr, margin=0.2):
    """Return cropped face images, largest face first."""
    crops = [crop_face(image_bgr, f["box"], margin) for f in detect_faces(image_bgr)]
    return [c for c in crops if c.size > 0]
