"""Usage: python extract_demo.py <image_or_video_path>"""
import os
import sys

import cv2

from detector.face import FaceDetector, draw_boxes
from detector.video import sample_frames

if len(sys.argv) != 2:
    sys.exit("Usage: python extract_demo.py <image_or_video_path>")

path = sys.argv[1]
os.makedirs("out", exist_ok=True)
det = FaceDetector()

if path.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
    items, fps = sample_frames(path, n=16)
    print(f"Sampled {len(items)} frames, fps={fps:.1f}")
else:
    bgr = cv2.imread(path)
    if bgr is None:
        sys.exit(f"Could not read image: {path}")
    items = [(0, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))]

total_faces = 0
for idx, rgb in items:
    crops = det.detect(rgb)
    total_faces += len(crops)
    annotated = draw_boxes(rgb, crops, [f"{c.score:.2f}" for c in crops])
    cv2.imwrite(f"out/frame{idx}_annotated.jpg", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
    for j, c in enumerate(crops):
        cv2.imwrite(f"out/frame{idx}_face{j}.jpg", cv2.cvtColor(c.image, cv2.COLOR_RGB2BGR))

print(f"Frames processed: {len(items)} | faces found: {total_faces}")
print("Results saved in out/")
det.close()
