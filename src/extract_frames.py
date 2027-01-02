import os
import cv2
import numpy as np

VIDEO_PATH = "data/samples/video1.mp4"
OUTPUT_DIR = "data/frames"
NUM_FRAMES = 10


def sample_frames(video_path, num_frames):
    """Return a list of num_frames BGR frames spread evenly across the video.
    Returns an empty list if the video can't be read."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Could not open", video_path)
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if total <= 0:
        print("Video has no readable frames:", video_path)
        cap.release()
        return []

    duration = total / fps if fps else 0
    print(f"Total frames: {total}, FPS: {fps:.1f}, duration: {duration:.1f} s")

    indices = np.linspace(0, total - 1, num_frames, dtype=int)

    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append(frame)

    cap.release()
    return frames


if __name__ == "__main__":
    frames = sample_frames(VIDEO_PATH, NUM_FRAMES)
    print(f"Got {len(frames)} frames")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for i, frame in enumerate(frames):
        cv2.imwrite(f"{OUTPUT_DIR}/frame_{i:02d}.jpg", frame)
    print(f"Saved frames to {OUTPUT_DIR}/")
