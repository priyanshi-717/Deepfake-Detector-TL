"""Task 4: Extract frames from a video with OpenCV.

Usage: python src/video_frames.py data/sample.mp4 [seconds_between_frames]
Saves one frame every N seconds (default 1) to outputs/frames/.
"""
import os
import sys

import cv2

video_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.mp4"
every_n_sec = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
out_dir = "outputs/frames"
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise IOError(f"Cannot open video: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS) or 30
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video: {width}x{height}, FPS={fps:.1f}, total frames={total}, duration={total / fps:.1f}s")

step = max(1, int(round(fps * every_n_sec)))  # fixed frame interval
print(f"Saving one frame every {step} frames ({every_n_sec}s)")

idx = saved = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % step == 0:
        name = f"{out_dir}/frame_{idx:05d}.jpg"
        cv2.imwrite(name, frame)
        saved += 1
    idx += 1

cap.release()
print(f"Read {idx} frames, saved {saved} frames to {out_dir}/")
