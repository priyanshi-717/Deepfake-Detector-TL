import cv2
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.frame_sampler import extract_frames

video_path = "../data/sample-video-landscape-1080p.mp4"

frames = extract_frames(video_path, interval=1)

print("Extracted frames:", len(frames))

for i, frame in enumerate(frames):

    cv2.imshow("Frame", frame)

    cv2.waitKey(500)

cv2.destroyAllWindows()