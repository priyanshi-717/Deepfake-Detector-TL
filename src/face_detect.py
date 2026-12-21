"""Face detection, bounding boxes and cropping.

Backends (tried in order):
  1. MediaPipe Tasks API (mediapipe >= 0.10.x, needs the BlazeFace .tflite model,
     downloaded automatically to models/ on first use)
  2. MediaPipe legacy `mp.solutions.face_detection` (older mediapipe versions)
  3. OpenCV Haar cascade (no extra downloads, less accurate)
"""
import os
import urllib.request

import cv2

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "blaze_face_short_range.tflite")


def _ensure_model(path=MODEL_PATH):
    path = os.path.abspath(path)
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


class FaceDetector:
    def __init__(self, min_confidence=0.5):
        self.backend = None
        self.min_confidence = min_confidence
        for init in (self._init_tasks, self._init_legacy, self._init_haar):
            try:
                init()
                break
            except Exception:
                continue
        if self.backend is None:
            raise RuntimeError(
                "No face detection backend could be initialised. If you are offline, "
                f"download {MODEL_URL} and save it as models/blaze_face_short_range.tflite, "
                "or install opencv-python (which ships the Haar cascade).")

    def _init_tasks(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=_ensure_model()),
            min_detection_confidence=self.min_confidence)
        self._mp = mp
        self._det = vision.FaceDetector.create_from_options(opts)
        self.backend = "mediapipe-tasks"

    def _init_legacy(self):
        import mediapipe as mp
        self._det = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=self.min_confidence)
        self.backend = "mediapipe-legacy"

    def _init_haar(self):
        path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        self._haar = cv2.CascadeClassifier(path)
        if self._haar.empty():
            raise RuntimeError("Haar cascade file not found")
        self.backend = "haar"

    def detect(self, bgr):
        """Return a list of (x, y, w, h, score) in pixel coordinates."""
        h, w = bgr.shape[:2]
        boxes = []
        if self.backend == "mediapipe-tasks":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            for d in self._det.detect(img).detections:
                bb = d.bounding_box
                boxes.append((bb.origin_x, bb.origin_y, bb.width, bb.height,
                              float(d.categories[0].score)))
        elif self.backend == "mediapipe-legacy":
            res = self._det.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            for d in (res.detections or []):
                bb = d.location_data.relative_bounding_box
                boxes.append((int(bb.xmin * w), int(bb.ymin * h),
                              int(bb.width * w), int(bb.height * h), float(d.score[0])))
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            for (x, y, bw, bh) in self._haar.detectMultiScale(gray, 1.1, 5, minSize=(40, 40)):
                boxes.append((int(x), int(y), int(bw), int(bh), 1.0))
        return boxes


def draw_boxes(bgr, boxes):
    out = bgr.copy()
    for (x, y, w, h, s) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"{s:.2f}", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return out


def crop_face(bgr, box, margin=0.2):
    """Crop a face with a relative margin, clamped to image bounds."""
    H, W = bgr.shape[:2]
    x, y, w, h, _ = box
    mx, my = int(w * margin), int(h * margin)
    x0, y0 = max(x - mx, 0), max(y - my, 0)
    x1, y1 = min(x + w + mx, W), min(y + h + my, H)
    if x1 <= x0 or y1 <= y0:
        return None
    return bgr[y0:y1, x0:x1]
