"""End-to-end Week 1 pipeline:

    Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images

Usage:
    python src/pipeline.py --video data/videos/sample.mp4 --every-seconds 1
"""
import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(__file__))
from face_detect import FaceDetector, crop_face, draw_boxes  # noqa: E402
from video_frames import extract_frames  # noqa: E402


def run(video, out_root="outputs", every_seconds=None, every_n=None,
        max_frames=None, min_conf=0.5, face_size=224):
    frames_dir = os.path.join(out_root, "frames")
    faces_dir = os.path.join(out_root, "faces")
    boxed_dir = os.path.join(out_root, "annotated")
    for d in (faces_dir, boxed_dir):
        os.makedirs(d, exist_ok=True)

    frames = extract_frames(video, frames_dir, every_seconds, every_n, max_frames)
    detector = FaceDetector(min_confidence=min_conf)
    print(f"Detector backend: {detector.backend}")

    n_faces, no_face = 0, []
    for idx, path in frames:
        img = cv2.imread(path)
        if img is None:
            continue
        boxes = detector.detect(img)
        if not boxes:               # handle frames with no face
            no_face.append(idx)
            continue
        cv2.imwrite(os.path.join(boxed_dir, f"frame_{idx:06d}.jpg"), draw_boxes(img, boxes))
        for k, box in enumerate(boxes):
            face = crop_face(img, box)
            if face is None or face.size == 0:
                continue
            face = cv2.resize(face, (face_size, face_size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(faces_dir, f"frame_{idx:06d}_face{k}.jpg"), face)
            n_faces += 1

    print(f"Frames processed: {len(frames)} | faces saved: {n_faces} | "
          f"frames with no face: {len(no_face)}")
    return n_faces, no_face


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--every-seconds", type=float, default=None)
    ap.add_argument("--every-n", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--min-conf", type=float, default=0.5)
    args = ap.parse_args()
    run(args.video, args.out, args.every_seconds, args.every_n, args.max_frames, args.min_conf)


if __name__ == "__main__":
    main()
