"""CLI utility to extract and crop faces from an image or video file."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_detector import FaceExtractor, open_rgb_image
from src.video_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, sample_video_frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract cropped faces from an image or video.")
    parser.add_argument("input_path", help="Path to input image or video file.")
    parser.add_argument("--output-dir", default="outputs/faces", help="Directory for cropped faces.")
    parser.add_argument("--num-frames", type=int, default=16, help="Frames to sample for videos.")
    parser.add_argument("--margin", type=float, default=0.35, help="Bounding-box padding ratio.")
    parser.add_argument(
        "--backend",
        choices=["auto", "mediapipe", "haar"],
        default="auto",
        help="Face detection backend.",
    )
    return parser.parse_args()


def _validate_media_path(input_path: Path) -> str:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    suffix = input_path.suffix.lower()
    if suffix not in (IMAGE_EXTENSIONS | VIDEO_EXTENSIONS):
        supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
        raise ValueError(f"Unsupported file extension '{suffix}'. Supported: {supported}")
    return suffix


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_path)
    suffix = _validate_media_path(input_path)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    with FaceExtractor(backend=args.backend, margin_ratio=args.margin) as extractor:
        if suffix in IMAGE_EXTENSIONS:
            image = open_rgb_image(input_path)
            faces = extractor.detect_faces(image)
            for idx, face in enumerate(faces):
                target = out_dir / f"{input_path.stem}_face_{idx}.png"
                face.crop.save(target)
                saved += 1
            print(f"Detected {len(faces)} face(s) in image; saved {saved} crop(s) to {out_dir}")
            return

        metadata, frames = sample_video_frames(input_path, num_frames=args.num_frames)
        for sampled in frames:
            faces = extractor.detect_faces(sampled.image, largest_only=True)
            for idx, face in enumerate(faces):
                target = out_dir / f"{input_path.stem}_f{sampled.frame_index:05d}_{idx}.png"
                face.crop.save(target)
                saved += 1

        print(
            f"Sampled {len(frames)}/{metadata.total_frames} frames ({metadata.duration_seconds}s); "
            f"saved {saved} face crop(s) to {out_dir}"
        )


if __name__ == "__main__":
    main()
