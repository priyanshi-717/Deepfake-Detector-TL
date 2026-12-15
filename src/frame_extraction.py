import cv2
import numpy as np


def extract_frames(video_path, num_frames=10):
    """Extract uniformly spaced frames from a video."""

    if num_frames <= 0:
        raise ValueError("Number of frames must be positive")

    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise ValueError("No frames found in video")

        indices = np.linspace(
            0,
            total_frames - 1,
            min(num_frames, total_frames),
            dtype=int
        )

        frames = []

        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ret, frame = cap.read()

            if not ret:
                raise RuntimeError(f"Unable to read frame {index}")

            frames.append((int(index), frame))

        return frames

    finally:
        cap.release()
