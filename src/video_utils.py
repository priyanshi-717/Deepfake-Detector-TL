"""Helpers for reading video files and sampling frames."""
import cv2
import numpy as np


def get_video_info(video_path):
    """Return basic facts about a video (frame count, fps, size)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    info = {
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    cap.release()
    return info


def sample_frames(video_path, num_frames=10):
    """Return (frames, indices): `num_frames` evenly spaced frames in BGR order."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise ValueError("Video has no readable frames")

    num_frames = max(1, min(num_frames, total))
    indices = np.linspace(0, total - 1, num_frames).astype(int)

    frames, used = [], []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
            used.append(int(idx))
    cap.release()
    return frames, used
