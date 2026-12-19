
import cv2
from pathlib import Path

# Input video
video_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.mp4"

# Output directory
output_dir = Path(__file__).resolve().parent.parent / "outputs" / "frames"
output_dir.mkdir(parents=True, exist_ok=True)

# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS.")

# Extract one frame every second
interval_seconds = 1

frame_interval = max(1, round(fps * interval_seconds))

frame_index = 0
saved_count = 0

print("Video FPS:", fps)
print("Frame interval:", frame_interval)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_index % frame_interval == 0:

        filename = f"frame_{frame_index:06d}.jpg"
        output_path = output_dir / filename

        success = cv2.imwrite(str(output_path), frame)

        if success:
            saved_count += 1
            timestamp = frame_index / fps

            print(
                f"Saved {filename} "
                f"at approximately {timestamp:.2f}s"
            )
        else:
            print("Failed to save:", filename)

    frame_index += 1

cap.release()

print("\nExtraction completed!")
print("Total frames read:", frame_index)
print("Total frames saved:", saved_count)
print("Output directory:", output_dir)
