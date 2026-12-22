import cv2
import os

video_path = "sample.mp4"
frames_dir = "week1/sample_outputs/extracted_frames"
os.makedirs(frames_dir, exist_ok=True)

# 1. Load the sample video
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError("Place a 'sample.mp4' file in the main project folder first.")

fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print(f"Video loaded | FPS: {fps} | Total Frames: {total_frames}")

# 2. Extract 1 frame every second (fixed frame interval = fps)
frame_idx = 0
saved_count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    if frame_idx % fps == 0:
        frame_filename = os.path.join(frames_dir, f"frame_{saved_count:03d}.jpg")
        cv2.imwrite(frame_filename, frame)
        saved_count += 1

        # Display the first extracted frame as a visual check
        if saved_count == 1:
            cv2.imshow("Sample Extracted Frame (Press any key)", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

    frame_idx += 1

cap.release()
print(f"Done! Extracted {saved_count} frames (1 per second) into '{frames_dir}'.")
