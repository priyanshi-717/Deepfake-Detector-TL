import cv2


def extract_frames(video_path, every_n=10, max_frames=30):
    """Return up to max_frames frames (BGR), taking every n-th frame."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    frames, i = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if i % every_n == 0:
            frames.append(frame)
        i += 1
    cap.release()
    return frames


if __name__ == "__main__":
    frames = extract_frames("data/sample.mp4")
    print(f"Got {len(frames)} frames, shape {frames[0].shape}")