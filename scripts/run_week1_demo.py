"""CLI demo for the Week 1 pipeline: Image/Video -> Frames -> Faces -> Tensors.

Usage:
    python scripts/run_week1_demo.py path/to/image_or_video
    python scripts/run_week1_demo.py path/to/video.mp4 --sample-fps 1.0 --padding 0.2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/run_week1_demo.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline import (
    extract_faces_from_media,
    save_face_crops,
    save_preview_grid,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Week 1 face extraction and tensor preprocessing pipeline."
    )
    parser.add_argument("media_path", type=Path, help="Input image or short video path.")
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Video sampling rate in frames per second (default: 1.0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional cap on the number of sampled video frames.",
    )
    parser.add_argument(
        "--padding",
        type=float,
        default=0.20,
        help="Padding ratio around each face box (default: 0.20 = 20%%).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.50,
        help="Minimum MediaPipe detection confidence (default: 0.50).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "week1_output",
        help="Directory to save cropped faces and preview grid.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = extract_faces_from_media(
        media_path=args.media_path,
        sample_fps=args.sample_fps,
        max_frames=args.max_frames,
        padding_ratio=args.padding,
        min_detection_confidence=args.min_confidence,
    )

    tensor = result.tensor_batch
    print(f"Source:              {result.source_path}")
    print(f"Frames sampled:      {result.total_frames_sampled}")
    print(f"Skipped (no face):   {result.skipped_frames_no_face}")
    print(f"Faces extracted:     {len(result.faces)}")
    print(f"Batch tensor shape:  {tuple(tensor.shape)}")
    print(f"Batch tensor dtype:  {tensor.dtype}")
    if tensor.numel() > 0:
        print(
            f"Normalized range:    min={tensor.min().item():.3f}, "
            f"max={tensor.max().item():.3f}, mean={tensor.mean().item():.3f}"
        )
        saved_crops = save_face_crops(result, args.out_dir / "crops")
        grid_path = save_preview_grid(result, args.out_dir / "preview_grid.png")
        print(f"Saved {len(saved_crops)} face crops to {args.out_dir / 'crops'}")
        if grid_path is not None:
            print(f"Saved preview grid to {grid_path}")
    else:
        print("No faces detected; nothing saved.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
