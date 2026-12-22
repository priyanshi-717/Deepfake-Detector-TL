import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

VIDEO_DIR = BASE_DIR / "data" / "test_videos"
OUTPUT_DIR = BASE_DIR / "data" / "extracted_frames"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

video_files = list(VIDEO_DIR.glob("*.mp4"))

if not video_files:
    raise FileNotFoundError("No MP4 videos found.")

for video_path in video_files:

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open: {video_path.name}")
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nProcessing: {video_path.name}")
    print("FPS:", fps)
    print("Total frames:", total_frames)

    frame_interval = max(1, int(fps))

    frame_number = 0
    saved_count = 0

    video_output_dir = OUTPUT_DIR / video_path.stem
    video_output_dir.mkdir(parents=True, exist_ok=True)

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_number % frame_interval == 0:
            output_path = video_output_dir / f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(str(output_path), frame)
            saved_count += 1

        frame_number += 1

    cap.release()

    print("Frames saved:", saved_count)

print("\nAll videos processed!")
