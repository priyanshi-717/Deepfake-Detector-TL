"""Run from the repository root with python -m scripts.extract_faces."""

import argparse
import json
from pathlib import Path

import cv2

from src.preprocessing import (
    DEFAULT_MARGIN,
    DEFAULT_MODEL_PATH,
    DEFAULT_SAMPLE_COUNT,
    MAX_SAMPLE_COUNT,
    FaceCrop,
    FaceDetectionError,
    FaceDetector,
    FrameFaces,
    crop_faces,
    extract_frame_faces,
    load_image,
    sample_video_frames,
)

MAX_SAVED_CROPS = 320


def save_png(path: Path, face: FaceCrop) -> None:
    bgr = cv2.cvtColor(face.image, cv2.COLOR_RGB2BGR)
    encoded, png = cv2.imencode(".png", bgr)
    if not encoded:
        raise OSError(f"Could not encode crop: {path}")
    with path.open("xb") as stream:
        payload = png.tobytes()
        if stream.write(payload) != len(payload):
            raise OSError(f"Incomplete crop write: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output_dir", type=Path, help="New directory for crops")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--frames", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--max-crops", type=int, default=32)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    args = parser.parse_args()
    if not 1 <= args.frames <= MAX_SAMPLE_COUNT:
        parser.error(f"--frames must be between 1 and {MAX_SAMPLE_COUNT}")
    if not 1 <= args.max_crops <= MAX_SAVED_CROPS:
        parser.error(f"--max-crops must be between 1 and {MAX_SAVED_CROPS}")
    if not 0 <= args.margin <= 1:
        parser.error("--margin must be between 0 and 1")

    try:
        detector = FaceDetector(args.model)
        is_video = args.input.suffix.lower() in {".mp4", ".avi"}
        if is_video:
            sample = sample_video_frames(args.input, args.frames)
            results = extract_frame_faces(sample.frames, detector, margin=args.margin)
        else:
            image = load_image(args.input)
            faces = crop_faces(image, detector.detect(image), margin=args.margin)
            results = iter((FrameFaces(0, 0.0, faces),))

        args.output_dir.mkdir(parents=True, exist_ok=False)
        sampled = detected = saved = 0
        for result in results:
            sampled += int(is_video)
            detected += len(result.faces)
            for rank, face in enumerate(result.faces, 1):
                if saved >= args.max_crops:
                    break
                prefix = f"frame_{result.frame_index:06d}" if is_video else "image"
                path = args.output_dir / f"{prefix}_face_{rank:02d}.png"
                save_png(path, face)
                saved += 1
                print(json.dumps({
                    "crop": str(path),
                    "frame_index": result.frame_index if is_video else None,
                    "timestamp_seconds": result.timestamp_seconds if is_video else None,
                    "box": face.detection.box,
                    "crop_box": face.crop_box,
                    "score": face.detection.score,
                }))
        print(json.dumps({
            "sampled_frames": sampled, "detected_faces": detected, "saved_crops": saved,
        }))
    except (OSError, ValueError, FaceDetectionError, cv2.error) as exc:
        parser.exit(1, f"Face extraction failed: {exc}\n")


if __name__ == "__main__":
    main()
