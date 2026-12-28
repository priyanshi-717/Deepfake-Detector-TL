
import cv2

def extract_frames(video_path, interval=1):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    duration = total_frames / fps if fps > 0 else 0

    print("FPS:", fps)
    print("Total frames:", total_frames)
    print("Duration:", duration)

    frames = []

    frame_interval = max(1, int(fps * interval))

    frame_number = 0

    while True:

        success, frame = cap.read()

        if not success:
            break

        if frame_number % frame_interval == 0:
            frames.append(frame)

        frame_number += 1

    cap.release()

    return frames