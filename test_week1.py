import argparse
import sys
from pathlib import Path

import cv2

from src.face_extractor import extract_faces
from src.frame_sampler import load_image, sample_video_frames

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Week 1 frame sampling and face extraction on an image or video."
    )
    parser.add_argument("--input", required=True, help="Path to an image or video file.")
    parser.add_argument(
        "--frames",
        type=int,
        default=10,
        help="Number of evenly spaced frames to sample from a video (default: 10).",
    )
    parser.add_argument(
        "--output",
        default="samples/output",
        help="Directory to save cropped face images (default: samples/output).",
    )
    return parser.parse_args()


def run_pipeline(input_path: Path, num_frames: int, output_dir: Path) -> None:
    ext = input_path.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        frames = [load_image(input_path)]
    elif ext in VIDEO_EXTENSIONS:
        frames = sample_video_frames(input_path, num_frames=num_frames)
    else:
        supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{input_path.suffix or '(none)'}'. "
            f"Supported formats: {supported}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    total_faces = 0
    frames_without_face = 0

    for frame_idx, frame_rgb in enumerate(frames):
        faces = extract_faces(frame_rgb)
        if not faces:
            frames_without_face += 1
            continue

        for face_idx, face_rgb in enumerate(faces):
            out_path = output_dir / f"{input_path.stem}_frame{frame_idx:03d}_face{face_idx:02d}.png"
            face_bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(out_path), face_bgr)
            total_faces += 1

    print(f"Input: {input_path}")
    print(f"Total frames sampled: {len(frames)}")
    print(f"Total faces extracted: {total_faces}")
    print(f"Frames with no face detected: {frames_without_face}")
    if total_faces > 0:
        print(f"Saved crops to: {output_dir}")


def main() -> int:
    args = parse_args()
    try:
        run_pipeline(Path(args.input), args.frames, Path(args.output))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
