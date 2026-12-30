"""Extract frames from a video file using OpenCV.

Supports sampling either at a fixed frame interval (`--every-n-frames`) or
at a fixed time interval in seconds (`--every-n-seconds`).
"""

import argparse
from pathlib import Path
from typing import Optional

import cv2


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    every_n_frames: int = 10,
    every_n_seconds: Optional[float] = None,
    max_frames: Optional[int] = None,
) -> int:
    """Extract frames from `video_path` and save them as JPEGs in `output_dir`.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory where extracted frames will be saved.
        every_n_frames: Save one frame every N frames (used when `every_n_seconds` is None).
        every_n_seconds: If set, compute frame step from video FPS so one frame is
            saved roughly every N seconds (e.g., 1.0 for 1 frame/sec).
        max_frames: Optional cap on how many frames to save.

    Returns:
        Number of frames written to disk.
    """
    video_file = Path(video_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_file}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if every_n_seconds is not None:
        if every_n_seconds <= 0:
            raise ValueError("every_n_seconds must be positive.")
        if fps <= 0:
            raise ValueError("Video FPS metadata is unavailable; use every_n_frames instead.")
        step = max(1, int(round(fps * every_n_seconds)))
    else:
        if every_n_frames < 1:
            raise ValueError("every_n_frames must be >= 1.")
        step = every_n_frames

    print(
        f"Video: {video_file.name} | FPS: {fps:.2f} | Total frames: {total_frames} "
        f"| Sampling every {step} frame(s)"
    )

    frame_idx = 0
    saved_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                out_path = out_dir / f"frame_{saved_count:04d}.jpg"
                cv2.imwrite(str(out_path), frame)
                saved_count += 1
                if max_frames is not None and saved_count >= max_frames:
                    break

            frame_idx += 1
    finally:
        cap.release()

    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract frames from a video using OpenCV.")
    parser.add_argument("--video", type=str, default="data/sample.mp4", help="Input video path.")
    parser.add_argument("--output-dir", type=str, default="outputs/frames", help="Output folder.")
    parser.add_argument(
        "--every-n-frames",
        type=int,
        default=10,
        help="Save one frame every N frames (ignored if --every-n-seconds is set).",
    )
    parser.add_argument(
        "--every-n-seconds",
        type=float,
        default=None,
        help="Save roughly one frame every N seconds using video FPS.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional max saved frames.")
    args = parser.parse_args()

    count = extract_frames(
        video_path=args.video,
        output_dir=args.output_dir,
        every_n_frames=args.every_n_frames,
        every_n_seconds=args.every_n_seconds,
        max_frames=args.max_frames,
    )
    print(f"Saved {count} frames to {args.output_dir}")


if __name__ == "__main__":
    main()
