"""Face detection and cropping using the MediaPipe Tasks API."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).parent / "assets" / "blaze_face_short_range.tflite"


@dataclass
class FaceCrop:
    image: np.ndarray                 # RGB crop, uint8
    box: Tuple[int, int, int, int]    # (x1, y1, x2, y2) in the original image
    score: float                      # detector confidence


class FaceDetector:
    def __init__(self, min_confidence: float = 0.5, padding: float = 0.25,
                 min_size: int = 40):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Face detector model not found at {MODEL_PATH}")
        self.padding = padding
        self.min_size = min_size
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_confidence,
        )
        self._det = vision.FaceDetector.create_from_options(options)

    def _pad_box(self, x1: int, y1: int, x2: int, y2: int,
                 w: int, h: int) -> Tuple[int, int, int, int]:
        px = int((x2 - x1) * self.padding)
        py = int((y2 - y1) * self.padding)
        return max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)

    def detect(self, rgb: np.ndarray) -> List[FaceCrop]:
       
        h, w = rgb.shape[:2]
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=np.ascontiguousarray(rgb))
        result = self._det.detect(mp_img)

        crops: List[FaceCrop] = []
        for d in result.detections:
            bb = d.bounding_box
            x1, y1 = bb.origin_x, bb.origin_y
            x2, y2 = x1 + bb.width, y1 + bb.height
            x1, y1, x2, y2 = self._pad_box(x1, y1, x2, y2, w, h)
            if (x2 - x1) < self.min_size or (y2 - y1) < self.min_size:
                continue
            crops.append(FaceCrop(rgb[y1:y2, x1:x2].copy(), (x1, y1, x2, y2),
                                  float(d.categories[0].score)))

        crops.sort(key=lambda c: (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]),
                   reverse=True)
        return crops

    def close(self) -> None:
        self._det.close()


def draw_boxes(rgb: np.ndarray, crops: List[FaceCrop],
               labels: Optional[List[str]] = None) -> np.ndarray:
 
    out = rgb.copy()
    for i, c in enumerate(crops):
        x1, y1, x2, y2 = c.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if labels:
            cv2.putText(out, labels[i], (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return out


# In the Kaggle training data the detected face box is a median 41% of image height.
FACE_FRACTION = 0.41


def matched_crop(rgb: np.ndarray, box: Tuple[int, int, int, int],
                 frac: float = FACE_FRACTION) -> np.ndarray:
    """Square crop centred on the face so that box height / crop side == frac.

    Uses reflect padding when the crop extends past the image border.
    """
    h, w = rgb.shape[:2]
    x1, y1, x2, y2 = box
    side = int(round((y2 - y1) / frac))
    side = max(32, min(side, 2 * max(h, w)))
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    pad = max(h, w)
    padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
    sx, sy = cx + pad - side // 2, cy + pad - side // 2
    return padded[sy:sy + side, sx:sx + side].copy()
