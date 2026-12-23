"""Video loading and frame extraction utilities."""

from pathlib import Path
import cv2
import numpy as np


def get_video_info(video_path: str | Path) -> dict:
    """Return basic metadata for a video file with a safe FPS fallback."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    raw_fps = cap.get(cv2.CAP_PROP_FPS)
    fps = float(raw_fps) if raw_fps and raw_fps > 0 else 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if frame_count > 0 else 0.0
    cap.release()

    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration": duration,
    }


def extract_frames(
    video_path: str | Path,
    out_dir: str | Path,
    mode: str = "even",
    step: int | None = None,
    num_frames: int = 16,
) -> list[tuple[int, Path]]:
    """Extract frames from a video and save them as JPEG files.

    Args:
        video_path: Path to the input video.
        out_dir: Directory where extracted frames will be saved.
        mode: Sampling strategy: '1fps', 'fixed', or 'even'.
        step: Frame interval when mode='fixed' (defaults to 12).
        num_frames: Target frame count when mode='even'.
    """
    info = get_video_info(video_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video_path}")

    target_indices: set[int] | None = None
    frame_step = 1

    if mode == "1fps":
        frame_step = max(1, int(round(info["fps"])))
    elif mode == "fixed":
        frame_step = max(1, int(step or 12))
    elif mode == "even":
        total = max(1, info["frame_count"])
        count = min(max(1, num_frames), total)
        target_indices = set(np.linspace(0, total - 1, count, dtype=int).tolist())
    else:
        cap.release()
        raise ValueError(f"Unsupported mode '{mode}'. Choose '1fps', 'fixed', or 'even'.")

    saved: list[tuple[int, Path]] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        should_save = (
            (idx in target_indices) if target_indices is not None else (idx % frame_step == 0)
        )
        if should_save:
            out_path = out_dir / f"frame_{idx:05d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved.append((idx, out_path))
        idx += 1

    cap.release()
    return saved
