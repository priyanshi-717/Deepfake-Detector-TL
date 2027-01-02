import cv2
import os

# Create output folder
os.makedirs("outputs/frames", exist_ok=True)

# Load video
cap = cv2.VideoCapture("samples/videos/test.mp4")

if not cap.isOpened():
    print("Video not found!")
    exit()

# Get video information
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

print("FPS:", fps)
print("Total frames:", int(total_frames))

# Extract one frame per second
frame_interval = max(1, round(fps))

frame_no = 0
saved_frames = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_no % frame_interval == 0:

        saved_frames += 1

        filename = f"outputs/frames/frame_{saved_frames}.jpg"

        cv2.imwrite(filename, frame)

        print("Saved:", filename)

    frame_no += 1

cap.release()

print("Total frames saved:", saved_frames)