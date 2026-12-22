from pathlib import Path

import cv2
import numpy as np


def load_image(image_path: str | Path) -> np.ndarray:
    """Read an image from disk and return it as an RGB NumPy array."""
    path = Path(image_path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise ValueError(f"Could not decode image: {path}")

    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _read_all_frames(cap: cv2.VideoCapture) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    return frames


def sample_video_frames(video_path: str | Path, num_frames: int = 12) -> list[np.ndarray]:
    """Extract up to `num_frames` evenly spaced RGB frames from a video."""
    if num_frames <= 0:
        raise ValueError("num_frames must be greater than 0")

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video: {path}")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Sequential fallback when metadata frame count is missing or smaller than num_frames
        if total_frames <= num_frames:
            frames = _read_all_frames(cap)
            if len(frames) <= num_frames:
                return frames
            indices = np.linspace(0, len(frames) - 1, num_frames, dtype=int)
            return [frames[i] for i in indices]

        frames = []
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame_bgr = cap.read()
            if ok:
                frames.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()
