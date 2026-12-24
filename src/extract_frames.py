from pathlib import Path
import cv2


def extract_frames(video_path: str, output_dir: str, every_n_frames: int = 10) -> int:
    video_file = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video open nahi ho paayi: {video_file}")

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % every_n_frames == 0:
            out_path = out_dir / f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_count += 1

        frame_idx += 1

    cap.release()
    return saved_count


if __name__ == "__main__":
    count = extract_frames("data/sample.mp4", "outputs/frames", every_n_frames=10)
    print(f"Saved {count} frames to outputs/frames")