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



def read_frames_at(video_path, indices):
    """Return (frames, used_indices) for the given frame numbers, in BGR order."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    frames, used = [], []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
            used.append(int(idx))
    cap.release()
    return frames, used

def sample_every(video_path, seconds=1.0):
    """Return one frame every `seconds` (frame step = fps * seconds)."""
    info = get_video_info(video_path)
    if info["frame_count"] <= 0:
        raise ValueError("Video has no readable frames")
    step = max(1, int(round((info["fps"] or 25.0) * seconds)))
    return read_frames_at(video_path, range(0, info["frame_count"], step))


def save_frames(frames, indices, out_dir):
    """Write each frame as frameNNNNN.jpg into out_dir and return the paths."""
    import os
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for frame, idx in zip(frames, indices):
        path = os.path.join(out_dir, f"frame{idx:05d}.jpg")
        cv2.imwrite(path, frame)
        paths.append(path)
    return paths
