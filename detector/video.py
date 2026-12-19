"""Video frame sampling with OpenCV."""

from typing import List, Tuple

import cv2
import numpy as np


def sample_frames(path: str, n: int = 16) -> Tuple[List[Tuple[int, np.ndarray]], float]:
    """Sample up to n evenly spaced frames from a video.

    Returns ([(frame_index, rgb_frame), ...], fps).
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames: List[Tuple[int, np.ndarray]] = []

    if total > 0:
        indices = np.linspace(0, total - 1, num=min(n, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if ok:
                frames.append((int(idx), cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    else:
        # Frame count unknown: read everything, then subsample.
        everything = []
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            everything.append((i, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            i += 1
        if everything:
            picks = np.linspace(0, len(everything) - 1,
                                num=min(n, len(everything)), dtype=int)
            frames = [everything[p] for p in picks]

    cap.release()
    return frames, fps
