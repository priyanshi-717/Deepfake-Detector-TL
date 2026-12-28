
import cv2

from src.frame_sampler import extract_frames
from src.face_detector import detect_faces

video_path = "sample.mp4"

frames = extract_frames(
    video_path,
    interval=1
)

print("Total extracted frames:", len(frames))

face_count = 0

for i, frame in enumerate(frames):

    faces = detect_faces(frame)

    print(f"Frame {i}: {len(faces)} faces detected")

    for j, face in enumerate(faces):

        filename = f"face_{i}_{j}.jpg"

        cv2.imwrite(filename, face)

        face_count += 1

print("Total faces saved:", face_count)