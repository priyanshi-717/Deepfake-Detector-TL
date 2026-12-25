import cv2
import math
from pathlib import Path


def extract_frames(video_path, output_dir, interval_seconds=1):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not math.isfinite(interval_seconds) or interval_seconds <= 0:
        raise ValueError("Sampling interval must be positive.")

    cap = cv2.VideoCapture(str(video_path))

    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open {video_path.name}")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Invalid video FPS.")

        output_dir.mkdir(parents=True, exist_ok=True)

        frame_interval = max(1, round(fps * interval_seconds))

        frame_index = 0
        saved_count = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if frame_index % frame_interval == 0:

                filename = f"frame_{frame_index:06d}.jpg"
                output_path = output_dir / filename

                if cv2.imwrite(str(output_path), frame):
                    saved_count += 1
                else:
                    print("Failed to save:", filename)

            frame_index += 1

        return saved_count

    finally:
        cap.release()


def main():

    base_dir = Path(__file__).resolve().parent.parent

    input_dir = base_dir / "sample_inputs"
    output_dir = base_dir / "outputs" / "batch_frames"

    supported_formats = {".mp4", ".avi", ".mov", ".mkv"}

    videos = sorted(
        path for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    if not videos:
        print("No videos found.")
        return

    print("Videos found:", len(videos))

    total_saved = 0

    for video in videos:

        print(f"\nProcessing: {video.name}")

        video_output = output_dir / video.name

        try:
            count = extract_frames(
                video,
                video_output,
                interval_seconds=1
            )

            print("Frames saved:", count)
            total_saved += count

        except (RuntimeError, ValueError, cv2.error, OSError) as error:
            print("Error:", error)

    print("\nBatch extraction completed!")
    print("Total frames saved:", total_saved)


if __name__ == "__main__":
    main()
