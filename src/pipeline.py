"""Integrated Week 1 video-processing pipeline for deepfake detection."""

import argparse
import re
import sys
from pathlib import Path

import cv2

from src.face_cropper import clamp_face_box, crop_faces
from src.face_detector import detect_faces
from src.video_processor import OWNED_FRAME_PATTERN, extract_frames, remove_matching_files

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "data" / "output" / "runs"

# Crops written by this pipeline: frame_00008_face_000.jpg
OWNED_CROP_PATTERN = re.compile(r"^frame_\d{5}_face_\d{3}\.jpg$")


def video_output_directories(
    video_path: str | Path,
    output_dir: str | Path | None = None,
) -> dict[str, Path]:
    """Build the output directories for one pipeline run.

    When `output_dir` is provided, it is used directly as this video's output
    directory (no extra video-name folder is nested inside it). When omitted,
    the output directory defaults to `<project>/data/output/runs/<video_stem>`.
    """
    if output_dir is not None:
        raw_output = str(output_dir).strip()
        if not raw_output:
            raise ValueError("Output directory path must not be empty.")
        root = Path(raw_output).expanduser()
    else:
        video_file = Path(video_path)
        stem = video_file.stem
        if not stem or stem in {".", ".."}:
            raise ValueError(f"Cannot derive an output folder name from: {video_file}")
        root = DEFAULT_OUTPUT_ROOT / stem

    return {
        "root": root,
        "frames": root / "01_frames",
        "detected": root / "02_detected_faces",
        "cropped": root / "03_cropped_faces",
    }


def process_video(
    video_path: str | Path,
    frames_dir: str | Path,
    detected_faces_dir: str | Path,
    cropped_faces_dir: str | Path,
) -> dict[str, int]:
    """Run frame extraction, face detection, and face cropping on a video.

    Args:
        video_path: Path to the input video file.
        frames_dir: Directory where extracted video frames will be saved.
        detected_faces_dir: Directory where annotated frames (with bounding
            boxes) will be saved.
        cropped_faces_dir: Directory where cropped face images will be saved.

    Returns:
        A dictionary with pipeline statistics:
            - total_frames_extracted: Number of frames saved in Stage 1.
            - total_frames_processed: Number of frames read in Stage 2.
            - total_faces_detected: Total faces detected across all frames.
            - total_cropped_faces_saved: Total cropped face JPGs saved.

    Raises:
        FileNotFoundError: If the video file or BlazeFace model is missing.
        ValueError: If the video cannot be opened or has invalid metadata.
        OSError: If a frame cannot be read or an output image fails to write.

    Only frames written by this call are processed. Before annotation and
    cropping, pipeline-owned files in the detected-face and cropped-face
    directories are removed (`frame_#####.jpg` and `frame_#####_face_###.jpg`).
    Other files in those directories are kept. Frame extraction applies the
    same rule inside `frames_dir`.
    """
    video_file = Path(video_path)
    frames_path = Path(frames_dir)
    detected_path = Path(detected_faces_dir)
    cropped_path = Path(cropped_faces_dir)

    # Stage 1: Extract frames. This validates the video before it deletes any
    # previously extracted frame_#####.jpg files.
    extraction_info = extract_frames(
        video_path=video_file,
        output_dir=frames_path,
    )
    total_frames_extracted = int(extraction_info["saved_frames"])
    frame_files = [Path(path) for path in extraction_info["saved_frame_paths"]]

    # This run owns only its annotated frames and crops. Clear those names
    # after the video is known to be readable, then write the new results.
    detected_path.mkdir(parents=True, exist_ok=True)
    cropped_path.mkdir(parents=True, exist_ok=True)
    remove_matching_files(detected_path, OWNED_FRAME_PATTERN)
    remove_matching_files(cropped_path, OWNED_CROP_PATTERN)

    # Stage 2 & Stage 3: Detect faces on each extracted frame and crop them.
    total_frames_processed = 0
    total_faces_detected = 0
    total_cropped_faces_saved = 0

    for frame_file in frame_files:
        # Load the original extracted frame without modifying it on disk.
        frame = cv2.imread(str(frame_file))
        if frame is None:
            raise OSError(f"Failed to load extracted frame: {frame_file}")

        total_frames_processed += 1

        # Detect faces using MediaPipe BlazeFace.
        faces = detect_faces(frame)
        total_faces_detected += len(faces)

        # Draw bounding boxes on a copy so the original frame remains intact.
        # Clamped corners match the region used by crop_faces().
        annotated_frame = frame.copy()
        for face in faces:
            clamped = clamp_face_box(frame.shape, face)
            if clamped is None:
                continue
            x1, y1, x2, y2 = clamped
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2,
            )

        annotated_file = detected_path / frame_file.name
        if not cv2.imwrite(str(annotated_file), annotated_frame):
            raise OSError(f"Failed to save annotated frame: {annotated_file}")

        # Crop detected faces from the original frame if any faces were found.
        if faces:
            saved_crops = crop_faces(
                image=frame,
                faces=faces,
                output_dir=cropped_path,
                prefix=f"{frame_file.stem}_face",
            )
            total_cropped_faces_saved += len(saved_crops)

    # Stage 4: Return summary statistics.
    return {
        "total_frames_extracted": total_frames_extracted,
        "total_frames_processed": total_frames_processed,
        "total_faces_detected": total_faces_detected,
        "total_cropped_faces_saved": total_cropped_faces_saved,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for `python -m src.pipeline`."""
    parser = argparse.ArgumentParser(
        description=(
            "Extract frames from a video, detect faces with BlazeFace, "
            "and save annotated frames and face crops."
        )
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help=(
            "Explicit output directory for this video. Contains 01_frames, "
            "02_detected_faces, and 03_cropped_faces directly (no extra "
            "video-name folder is nested). Defaults to "
            "data/output/runs/<video_stem>."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline from command-line arguments.

    Returns:
        `0` when the pipeline finishes, `1` when it fails.
    """
    args = build_parser().parse_args(argv)
    try:
        directories = video_output_directories(args.input, args.output)
        stats = process_video(
            video_path=args.input,
            frames_dir=directories["frames"],
            detected_faces_dir=directories["detected"],
            cropped_faces_dir=directories["cropped"],
        )
    except (FileNotFoundError, TypeError, ValueError, OSError) as exc:
        print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1

    print("Pipeline completed successfully:")
    print(f"  Input video:                 {args.input}")
    print(f"  Output directory:            {directories['root']}")
    print(f"  Total frames extracted:      {stats['total_frames_extracted']}")
    print(f"  Total frames processed:      {stats['total_frames_processed']}")
    print(f"  Total faces detected:        {stats['total_faces_detected']}")
    print(f"  Total cropped faces saved:   {stats['total_cropped_faces_saved']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
