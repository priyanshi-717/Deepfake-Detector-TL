"""Face detection (Week 1 logic, reusable). Returns face crops instead of saving files.

Pass 1 runs the detector on the whole image.
Pass 2 (fallback, only if pass 1 finds no face): the short-range BlazeFace model shrinks
its input to ~128x128, so small faces in large scenes vanish. Searching overlapping tiles
enlarges them. Overlapping boxes are merged: a box that lies mostly inside a bigger box is
treated as the same face and dropped.
"""
from pathlib import Path

import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite")
PADDING = 0.2              # extra margin around the face (20%)
MIN_CONFIDENCE = 0.5       # detection threshold (whole image)
USE_TILING = True          # enable the small-face fallback
TILE_ONLY_IF_NO_FACE = True   # True: tiles run only when the whole image has no face
TILE_MIN_CONFIDENCE = 0.6  # stricter threshold for tile detections (fewer false alarms)
TILE_FRACTIONS = (0.5, 0.33)  # tile size as a fraction of the image
CONTAINMENT = 0.5          # box is a duplicate if this fraction of it lies inside a kept box

_detector = None


def get_detector():
    """Create the MediaPipe face detector once and reuse it."""
    global _detector
    if _detector is None:
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            min_detection_confidence=MIN_CONFIDENCE,
        )
        _detector = vision.FaceDetector.create_from_options(options)
    return _detector


def _detect_region(rgb, x0, y0, x1, y1):
    """Detect on one region; return boxes (x, y, w, h, score) in full-image coordinates."""
    region = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    result = get_detector().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=region))
    boxes = []
    for det in result.detections:
        b = det.bounding_box
        boxes.append((int(b.origin_x) + x0, int(b.origin_y) + y0,
                      int(b.width), int(b.height), float(det.categories[0].score)))
    return boxes


def _positions(total, size, stride):
    """Start positions for tiles along one axis, always including the last edge."""
    pos = list(range(0, max(1, total - size + 1), stride))
    if total > size and pos[-1] != total - size:
        pos.append(total - size)
    return pos


def _merge(boxes):
    """Keep the largest boxes; drop any box mostly contained in an already kept box."""
    kept = []
    for x, y, w, h, s in sorted(boxes, key=lambda b: b[2] * b[3], reverse=True):
        duplicate = False
        for kx, ky, kw, kh, _ in kept:
            ix = max(0, min(x + w, kx + kw) - max(x, kx))
            iy = max(0, min(y + h, ky + kh) - max(y, ky))
            if ix * iy / float(min(w * h, kw * kh)) > CONTAINMENT:
                duplicate = True
                break
        if not duplicate:
            kept.append((x, y, w, h, s))
    return kept


def detect_faces(image_rgb):
    """Detect faces in an RGB uint8 array (H, W, 3).

    Returns a list of dicts: {"box": (x1, y1, x2, y2), "score": float, "crop": RGB array}
    The list is empty if no face is found.
    """
    h, w = image_rgb.shape[:2]
    rgb = np.ascontiguousarray(image_rgb, dtype=np.uint8)

    boxes = _detect_region(rgb, 0, 0, w, h)  # pass 1: whole image

    if USE_TILING and not (TILE_ONLY_IF_NO_FACE and boxes):  # pass 2: tiles
        for frac in TILE_FRACTIONS:
            tw, th = int(w * frac), int(h * frac)
            sx, sy = max(1, tw // 2), max(1, th // 2)
            for y0 in _positions(h, th, sy):
                for x0 in _positions(w, tw, sx):
                    boxes += [b for b in _detect_region(rgb, x0, y0, x0 + tw, y0 + th)
                              if b[4] >= TILE_MIN_CONFIDENCE]

    if not boxes:
        return []

    faces = []
    for bx, by, bw, bh, score in _merge(boxes):
        x1 = max(0, int(bx - PADDING * bw))
        y1 = max(0, int(by - PADDING * bh))
        x2 = min(w, int(bx + bw * (1 + PADDING)))
        y2 = min(h, int(by + bh * (1 + PADDING)))
        if x2 <= x1 or y2 <= y1:
            continue
        faces.append({"box": (x1, y1, x2, y2), "score": score, "crop": rgb[y1:y2, x1:x2].copy()})
    return faces
