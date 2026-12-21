"""Extract frames from a video with OpenCV.

Usage:
    python src/video_frames.py --video data/videos/sample.mp4 --out outputs/frames --every-seconds 1
    python src/video_frames.py --video data/videos/sample.mp4 --out outputs/frames --every-n 10
"""
import argparse
import os

import cv2


def extract_frames(video_path, out_dir, every_seconds=None, every_n=None, max_frames=None):
    """Save frames to out_dir. Returns a list of (frame_index, saved_path).

    Choose a sampling rule: every_seconds (time based) or every_n (frame based).
    If neither is given, every frame is saved.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"FPS: {fps:.2f}, total frames: {total}")

    if every_seconds:
        step = max(int(round(fps * every_seconds)), 1)
    elif every_n:
        step = max(int(every_n), 1)
    else:
        step = 1

    os.makedirs(out_dir, exist_ok=True)
    saved, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            path = os.path.join(out_dir, f"frame_{idx:06d}.jpg")
            cv2.imwrite(path, frame)
            saved.append((idx, path))
            if max_frames and len(saved) >= max_frames:
                break
        idx += 1
    cap.release()
    print(f"Saved {len(saved)} frames to {out_dir} (step={step})")
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", default="outputs/frames")
    ap.add_argument("--every-seconds", type=float, default=None)
    ap.add_argument("--every-n", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()
    extract_frames(args.video, args.out, args.every_seconds, args.every_n, args.max_frames)


if __name__ == "__main__":
    main()
