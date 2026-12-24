"""Video processing utilities for extracting frames from video files."""

import re
from pathlib import Path
from typing import Any

import cv2

# Pipeline-owned extracted/annotated frames use this exact name.
OWNED_FRAME_PATTERN = re.compile(r"^frame_\d{5}\.jpg$")


def remove_matching_files(directory: str | Path, pattern: re.Pattern[str]) -> None:
    """Delete files directly inside `directory` whose names match `pattern`.

    Subdirectories and non-matching files are left untouched. Missing directories
    are ignored so callers can clean an output folder before creating it.
    """
    directory_path = Path(directory)
    if not directory_path.exists():
        return
    for path in directory_path.iterdir():
        if path.is_file() and pattern.match(path.name):
            path.unlink()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    frames_per_second: float = 1.0,
) -> dict[str, Any]:
    """Extract frames from a video at a fixed rate and save them as JPG images.

    Args:
        video_path: Path to the input video file.
        output_dir: Directory where extracted JPG frames will be saved.
        frames_per_second: Number of frames to extract per second of video.
            Defaults to 1.0 (one frame per second).

    Returns:
        A dictionary containing video and extraction metadata:
            - video_path (str): Input video file path.
            - output_dir (str): Directory containing saved frames.
            - fps (float): Frames per second of the input video.
            - total_frames (int): Total frame count reported by the video.
            - duration_seconds (float): Estimated video duration in seconds.
            - frame_interval (int): Number of frames skipped between saves.
            - saved_frames (int): Total number of JPG frames saved.
            - saved_frame_paths (list[str]): Paths of the JPG frames written
              by this call, in order.

    Raises:
        FileNotFoundError: If the video file does not exist.
        ValueError: If `frames_per_second` is not positive, the video cannot be
            opened, or the video reports an invalid FPS.
        OSError: If a frame fails to write to disk.

    Before writing, removes existing `frame_#####.jpg` files in `output_dir`.
    Other files in that directory are kept. Removal happens only after the video
    opens and reports a positive FPS, so an unreadable video does not wipe an
    earlier successful extraction.
    """
    if frames_per_second <= 0:
        raise ValueError("frames_per_second must be greater than 0.")

    video_file = Path(video_path)
    if not video_file.is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")

    output_path = Path(output_dir)

    cap: cv2.VideoCapture | None = None
    try:
        cap = cv2.VideoCapture(str(video_file))
        if not cap.isOpened():
            raise ValueError(f"Failed to open video file: {video_file}")

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            raise ValueError(f"Invalid FPS ({fps}) reported for video: {video_file}")

        # The video is readable. Create the output folder and drop only this
        # extractor's previous frames. Other files in the folder are kept.
        output_path.mkdir(parents=True, exist_ok=True)
        remove_matching_files(output_path, OWNED_FRAME_PATTERN)

        # Determine how many frames to step for the requested extraction rate.
        frame_interval = max(1, round(fps / frames_per_second))
        duration_seconds = total_frames / fps if total_frames > 0 else 0.0

        frame_index = 0
        saved_frames = 0
        saved_frame_paths: list[str] = []

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_index % frame_interval == 0:
                frame_file = output_path / f"frame_{saved_frames:05d}.jpg"
                if not cv2.imwrite(str(frame_file), frame):
                    raise OSError(f"Failed to write frame to {frame_file}")
                saved_frames += 1
                saved_frame_paths.append(str(frame_file))

            frame_index += 1

        return {
            "video_path": str(video_file),
            "output_dir": str(output_path),
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": round(duration_seconds, 2),
            "frame_interval": frame_interval,
            "saved_frames": saved_frames,
            "saved_frame_paths": saved_frame_paths,
        }
    finally:
        # Always release the VideoCapture resource, even if an exception is raised.
        if cap is not None:
            cap.release()
