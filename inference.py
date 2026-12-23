"""Frozen 4:3 model inference. No training, no threshold tuning."""
from pathlib import Path
import math
import tempfile
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image, ImageOps
from threading import RLock
from deepfake_utils import create_detector, detect_faces, crop_faces

MODEL_PATH = Path(__file__).resolve().parent / "stage2_best_model.keras"
IMAGE_SIZE = 224
THRESHOLD = 0.5
MAX_PIXELS = 25_000_000
LOCK = RLock()


def load_resources():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Add your final 4:3 stage2_best_model.keras beside app.py.")
    model = tf.keras.models.load_model(str(MODEL_PATH), compile=False)
    if tuple(model.input_shape[1:]) != (224, 224, 3) or tuple(model.output_shape[1:]) != (1,):
        raise ValueError("Checkpoint does not match the expected 224×224 RGB binary classifier.")
    detector = create_detector("full", confidence=0.5)
    return model, detector


def read_image(file):
    with Image.open(file) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds 25 megapixels.")
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def preprocess(face):
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    x = tf.image.resize_with_pad(rgb, IMAGE_SIZE, IMAGE_SIZE, antialias=False)
    return tf.cast(x, tf.float32)  # preserve 0–255; no external /255 normalization


def classify_frame(frame, model, detector):
    """Return a probability and RGB preview for each detected face."""
    with LOCK:  # MediaPipe detector shared between Streamlit sessions
        detections = detect_faces(frame, detector).detections
        crops = crop_faces(frame, detections)
        if not crops:
            return []
        inputs = tf.stack([preprocess(crop) for crop in crops])
        scores = np.asarray(model.predict(inputs, batch_size=32, verbose=0)).reshape(-1)
        if len(scores) != len(crops) or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Model did not return valid sigmoid scores.")
    return [{"fake_score": float(p),
             "preview": np.clip(tensor.numpy(), 0, 255).astype(np.uint8)}
            for tensor, p in zip(inputs, scores)]


def summarize(scores):
    """Mean face score, as used in the exploratory video benchmark."""
    if not scores:
        return None
    score = float(np.mean(scores))
    return {"fake_score": score, "real_score": 1-score,
            "label": "Fake" if score >= THRESHOLD else "Real"}


def scan_video(file, suffix, n_frames, model, detector, progress=None):
    """Seek evenly spaced frames, classify faces, cleanup temporary upload."""
    if not 1 <= n_frames <= 20:
        raise ValueError("Choose 1–20 frames.")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / ("upload" + suffix)
        with path.open("wb") as f:
            f.write(file.getbuffer())
        cap = cv2.VideoCapture(str(path))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open video. Try an MP4 encoded with H.264.")
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if frame_count <= 0 or not math.isfinite(fps) or fps <= 0:
                raise ValueError("Video metadata unavailable. Try re-encoding to MP4.")
            if frame_count / fps > 120:
                raise ValueError("Upload a video at most 2 minutes long.")
            indices = np.unique(np.linspace(0, frame_count-1, n_frames, dtype=int))
            rows, previews, scores, decoded = [], [], [], 0
            for i, idx in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                timestamp = float(idx / fps)
                if not ok:
                    rows.append({"Frame": int(idx), "Time (s)": round(timestamp, 2),
                                 "Faces": 0, "Fake score": None, "Status": "Decode failed"})
                else:
                    decoded += 1
                    if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
                        raise ValueError("Video frame exceeds 25 megapixels.")
                    faces = classify_frame(frame, model, detector)
                    fs = [item["fake_score"] for item in faces]
                    scores.extend(fs)
                    rows.append({"Frame": int(idx), "Time (s)": round(timestamp, 2),
                                 "Faces": len(fs), "Fake score": float(np.mean(fs)) if fs else None,
                                 "Status": "Scored" if fs else "No face"})
                    for face in faces[:max(0, 12-len(previews))]:
                        previews.append({"frame": int(idx), **face})
                if progress:
                    progress(i+1, len(indices))
            return {"decision": summarize(scores), "rows": rows, "previews": previews,
                    "faces": len(scores), "decoded": decoded, "requested": len(indices),
                    "duration": frame_count/fps}
        finally:
            cap.release()
