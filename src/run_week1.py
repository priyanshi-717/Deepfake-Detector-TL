"""Week 1 milestone: video -> frame extraction -> face detection -> face crops -> saved images.

Run:  python -m src.run_week1 --video samples/clip.mp4 --frames 10
      python -m src.run_week1 --video samples/clip.mp4 --every-seconds 1
Outputs go to docs/week1/{frames,annotated,faces}.
"""
import argparse
import os

import cv2

from src.face_extraction import active_backend, crop_face, detect_faces
from src.video_utils import get_video_info, sample_every, sample_frames, save_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="docs/week1")
    parser.add_argument("--frames", type=int, default=10, help="number of evenly spaced frames")
    parser.add_argument("--every-seconds", type=float, default=None,
                        help="take one frame every N seconds instead")
    args = parser.parse_args()

    print("Video info:", get_video_info(args.video))
    if args.every_seconds:
        frames, indices = sample_every(args.video, args.every_seconds)
    else:
        frames, indices = sample_frames(args.video, args.frames)
    save_frames(frames, indices, os.path.join(args.out, "frames"))

    annotated_dir = os.path.join(args.out, "annotated")
    faces_dir = os.path.join(args.out, "faces")
    os.makedirs(annotated_dir, exist_ok=True)
    os.makedirs(faces_dir, exist_ok=True)

    saved, no_face = 0, 0
    for frame, idx in zip(frames, indices):
        detections = detect_faces(frame)
        if not detections:
            no_face += 1
            print(f"Frame {idx}: no face found")
            continue
        marked = frame.copy()
        for j, det in enumerate(detections):
            x, y, w, h = det["box"]
            cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.imwrite(os.path.join(faces_dir, f"frame{idx:05d}_face{j}.jpg"),
                        crop_face(frame, det["box"]))
            saved += 1
        cv2.imwrite(os.path.join(annotated_dir, f"frame{idx:05d}.jpg"), marked)

    print(f"Detector: {active_backend()}")
    print(f"{len(frames)} frames saved, {no_face} without a face, {saved} face crops in {faces_dir}")


if __name__ == "__main__":
    main()
