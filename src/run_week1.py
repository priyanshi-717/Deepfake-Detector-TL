"""Week 1 milestone: load a video, sample frames, crop faces, save them.

Run:  python -m src.run_week1 --video samples/clip.mp4 --frames 10
"""
import argparse
import os

import cv2

from src.face_extraction import extract_faces
from src.video_utils import get_video_info, sample_frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--out", default="samples/faces")
    parser.add_argument("--frames", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print("Video info:", get_video_info(args.video))

    frames, indices = sample_frames(args.video, args.frames)
    saved = 0
    for frame, idx in zip(frames, indices):
        for j, face in enumerate(extract_faces(frame)):
            cv2.imwrite(os.path.join(args.out, f"frame{idx:05d}_face{j}.jpg"), face)
            saved += 1
    print(f"Sampled {len(frames)} frames, saved {saved} face crops to {args.out}")


if __name__ == "__main__":
    main()
