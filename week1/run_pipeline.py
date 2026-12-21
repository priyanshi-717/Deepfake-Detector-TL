"""Run the Week 1 pipeline: video -> frames -> face boxes and face crops."""
from __future__ import annotations

import argparse
from pathlib import Path

from face_detection import detect_and_crop
from video_processing import extract_frames


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract video frames and crop detected faces.")
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--every-seconds", type=float, default=1.0)
    args = parser.parse_args()

    frames_dir = args.output_dir / "frames"
    faces_dir = args.output_dir / "faces"
    extract_frames(args.video, frames_dir, every_seconds=args.every_seconds)

    total_faces = 0
    for frame_path in sorted(frames_dir.glob("*.jpg")):
        total_faces += detect_and_crop(frame_path, faces_dir)

    print(f"Pipeline complete. Extracted frames: {len(list(frames_dir.glob('*.jpg')))}")
    print(f"Detected faces: {total_faces}")
    print(f"Results are in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
