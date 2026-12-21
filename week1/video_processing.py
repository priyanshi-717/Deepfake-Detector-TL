"""Extract video frames at a time interval or fixed frame interval.

Examples:
    python week1/video_processing.py --video sample.mp4 --every-seconds 1
    python week1/video_processing.py --video sample.mp4 --every-n-frames 30
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def extract_frames(
    video_path: Path,
    output_dir: Path,
    every_seconds: float | None = 1.0,
    every_n_frames: int | None = None,
) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"FPS: {fps:.2f}; total frames: {total_frames}")

    if every_n_frames is not None:
        if every_n_frames < 1:
            raise ValueError("--every-n-frames must be at least 1")
        frame_step = every_n_frames
    else:
        if every_seconds is None or every_seconds <= 0:
            raise ValueError("--every-seconds must be greater than zero")
        if fps <= 0:
            raise RuntimeError("Video FPS is unavailable; use a video with valid metadata.")
        frame_step = max(1, round(fps * every_seconds))

    saved = 0
    frame_index = 0
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame_index % frame_step == 0:
                frame_path = output_dir / f"frame_{frame_index:06d}.jpg"
                if cv2.imwrite(str(frame_path), frame):
                    saved += 1
            frame_index += 1
    finally:
        capture.release()

    print(f"Read {frame_index} frames; saved {saved} frames to {output_dir.resolve()}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from a video.")
    parser.add_argument("--video", required=True, type=Path, help="Input video path.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/frames"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--every-seconds", type=float, default=1.0)
    group.add_argument("--every-n-frames", type=int)
    args = parser.parse_args()
    extract_frames(args.video, args.output_dir, args.every_seconds, args.every_n_frames)


if __name__ == "__main__":
    main()
