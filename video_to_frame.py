import os
import cv2 as cv

VIDEO_PATH = "sample_video.mp4"
OUTPUT_DIR = "frames"

os.makedirs(OUTPUT_DIR, exist_ok=True)

cap = cv.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

fps = int(cap.get(cv.CAP_PROP_FPS))
if fps <= 0:
    fps = 30  

print(f"Video FPS: {fps} | Saving 1 frame every {fps} frames...")

frame_count = 0
saved_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % fps == 0:
        out_path = os.path.join(OUTPUT_DIR, f"frame_{saved_count:04d}.jpg")
        cv.imwrite(out_path, frame)
        print(f"Saved: {out_path}")
        saved_count += 1

    frame_count += 1

cap.release()
print(f"Done! Extracted {saved_count} frames into '{OUTPUT_DIR}/'.")