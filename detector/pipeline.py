"""End-to-end inference: image/video -> faces -> matched crops -> fake score."""
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from detector.face import FACE_FRACTION, FaceDetector, matched_crop
from detector.models import CANDIDATES, FAKE_LABEL_OVERRIDES, DeepfakeClassifier
from detector.video import sample_frames


@dataclass
class FaceResult:
    box: Tuple[int, int, int, int]   # (x1, y1, x2, y2) in the analysed image
    score: float                     # face detector confidence
    crop: np.ndarray                 # matched crop actually fed to the model (RGB)
    p_fake: float                    # model output for "fake"


@dataclass
class FrameResult:
    index: int
    faces: List[FaceResult]          # empty if no face found


class DeepfakePipeline:
    def __init__(self, model_key: str = "dima806", face_fraction: float = FACE_FRACTION):
        if model_key not in CANDIDATES:
            raise ValueError(f"Unknown model '{model_key}'. Options: {list(CANDIDATES)}")
        self.model_key = model_key
        self.fraction = face_fraction
        self.detector = FaceDetector(padding=0.0, min_size=20)
        self.clf = DeepfakeClassifier(CANDIDATES[model_key],
                                      fake_label=FAKE_LABEL_OVERRIDES.get(model_key))

    def analyze_image(self, rgb: np.ndarray) -> List[FaceResult]:
        """Score every face in an RGB image, largest face first."""
        faces = self.detector.detect(rgb)
        if not faces:
            return []
        crops = [matched_crop(rgb, f.box, self.fraction) for f in faces]
        probs = self.clf.predict(crops)
        return [FaceResult(f.box, f.score, c, float(p))
                for f, c, p in zip(faces, crops, probs)]

    def analyze_video(self, path: str, n_frames: int = 16) -> Tuple[List[FrameResult], float]:
        """Sample frames, score the largest face in each. Returns (results, fps)."""
        sampled, fps = sample_frames(path, n=n_frames)
        detections = []
        for idx, rgb in sampled:
            faces = self.detector.detect(rgb)
            if faces:
                f = faces[0]
                detections.append((idx, f, matched_crop(rgb, f.box, self.fraction)))
        probs = self.clf.predict([c for _, _, c in detections]) if detections else []
        by_idx = {idx: FaceResult(f.box, f.score, c, float(p))
                  for (idx, f, c), p in zip(detections, probs)}
        results = [FrameResult(idx, [by_idx[idx]] if idx in by_idx else [])
                   for idx, _ in sampled]
        return results, fps
