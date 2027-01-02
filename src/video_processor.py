"""Week 1 video pipeline: extract frames at a set interval, detect faces, and save crops."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path

import cv2

# Support both `python -m src.video_processor` and direct script execution in VS Code.
try:
    from src.face_detector import FaceDetectorPipeline, draw_detections
except ModuleNotFoundError as exc:
    if exc.name != "src":
        raise
    from face_detector import FaceDetectorPipeline, draw_detections


@dataclass
class VideoProcessingSummary:
    """Tracks metadata and counts produced while processing a single video."""

    video_path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    frame_step: int
    sampled_frames: int
    frames_with_faces: int
    frames_without_faces: int
    total_faces: int
    frames_dir: Path
    faces_dir: Path
    visuals_dir: Path
    stopped_early: bool


def compute_frame_step(
    fps: float,
    interval_sec: float | None = None,
    frame_step: int | None = None,
) -> int:
    """Convert either a fixed frame step or a time interval (seconds) into a frame stride."""
    if frame_step is not None:
        if frame_step < 1:
            raise ValueError("frame_step must be >= 1")
        return frame_step

    target_interval = 1.0 if interval_sec is None else interval_sec
    if target_interval <= 0.0:
        raise ValueError("interval_sec must be > 0.0")

    effective_fps = fps if (math.isfinite(fps) and fps > 0.0) else 30.0
    return max(1, round(effective_fps * target_interval))


def find_default_video(samples_dir: Path) -> Path:
    """Pick the first supported video inside data/samples/."""
    for ext in ("*.mp4", "*.mov", "*.avi", "*.mkv", "*.webm"):
        matches = sorted(samples_dir.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No sample video found in {samples_dir}. Add a short .mp4/.mov/.webm clip and re-run."
    )


def process_video(
    video_path: Path,
    output_root: Path = Path("outputs"),
    interval_sec: float | None = None,
    frame_step: int | None = None,
    max_frames: int | None = 30,
    min_detection_confidence: float = 0.5,
    crop_margin: float = 0.2,
) -> VideoProcessingSummary:
    """Sample frames from a video, detect/crop faces, and write frames, crops, and visuals."""
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be >= 1")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video (invalid or unsupported file): {video_path}")

    safe_stem = video_path.stem.strip().replace(" ", "_") or "video"
    frames_dir = output_root / "frames" / safe_stem
    faces_dir = output_root / "faces" / safe_stem
    visuals_dir = output_root / "visuals" / safe_stem
    frames_dir.mkdir(parents=True, exist_ok=True)
    faces_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    sampled_frames = 0
    frames_with_faces = 0
    frames_without_faces = 0
    total_faces = 0
    stopped_early = False

    try:
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps_valid = math.isfinite(raw_fps) and raw_fps > 0.0
        effective_fps = raw_fps if fps_valid else 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        step = compute_frame_step(raw_fps, interval_sec=interval_sec, frame_step=frame_step)

        if not fps_valid and frame_step is None:
            print("Warning: Video reported invalid FPS; assuming 30.0 FPS for interval sampling.")

        with FaceDetectorPipeline(
            min_detection_confidence=min_detection_confidence,
            crop_margin=crop_margin,
        ) as detector:
            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                if frame_idx % step == 0:
                    if max_frames is not None and sampled_frames >= max_frames:
                        stopped_early = True
                        break

                    timestamp_sec = frame_idx / effective_fps
                    frame_path = frames_dir / f"frame_{frame_idx:06d}.jpg"
                    cv2.imwrite(str(frame_path), frame_bgr)

                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    faces = detector.detect_faces(frame_rgb)
                    sampled_frames += 1

                    if not faces:
                        frames_without_faces += 1
                        print(
                            f"  [frame {frame_idx:05d} | {timestamp_sec:5.2f}s] "
                            "No face detected (saved raw frame only)"
                        )
                    else:
                        frames_with_faces += 1
                        total_faces += len(faces)
                        for face_idx, face in enumerate(faces, start=1):
                            crop_path = faces_dir / f"frame_{frame_idx:06d}_face_{face_idx}.jpg"
                            cv2.imwrite(
                                str(crop_path),
                                cv2.cvtColor(face.crop_rgb, cv2.COLOR_RGB2BGR),
                            )
                        annotated_rgb = draw_detections(frame_rgb, faces)
                        annotated_path = visuals_dir / f"frame_{frame_idx:06d}_annotated.jpg"
                        cv2.imwrite(
                            str(annotated_path),
                            cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR),
                        )
                        print(
                            f"  [frame {frame_idx:05d} | {timestamp_sec:5.2f}s] "
                            f"Detected {len(faces)} face(s)"
                        )

                frame_idx += 1
    finally:
        cap.release()

    return VideoProcessingSummary(
        video_path=video_path,
        width=width,
        height=height,
        fps=raw_fps if fps_valid else 0.0,
        total_frames=total_frames,
        frame_step=step,
        sampled_frames=sampled_frames,
        frames_with_faces=frames_with_faces,
        frames_without_faces=frames_without_faces,
        total_faces=total_faces,
        frames_dir=frames_dir,
        faces_dir=faces_dir,
        visuals_dir=visuals_dir,
        stopped_early=stopped_early,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract frames from a video and detect/crop faces using MediaPipe."
    )
    parser.add_argument("--video", type=Path, default=None, help="Path to an input video file.")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--interval-sec",
        type=float,
        default=None,
        help="Sample roughly one frame every N seconds (default: 1.0s).",
    )
    sampling.add_argument(
        "--frame-step",
        type=int,
        default=None,
        help="Sample strictly every Nth frame instead of by seconds.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=30,
        help="Safety cap on sampled frames per video (default: 30).",
    )
    parser.add_argument("--min-conf", type=float, default=0.5, help="Minimum face confidence.")
    parser.add_argument("--margin", type=float, default=0.2, help="Padding fraction around box.")
    args = parser.parse_args()

    video_path = args.video if args.video is not None else find_default_video(Path("data/samples"))
    summary = process_video(
        video_path=video_path,
        interval_sec=args.interval_sec,
        frame_step=args.frame_step,
        max_frames=args.max_frames,
        min_detection_confidence=args.min_conf,
        crop_margin=args.margin,
    )

    print("\n--- Video Processing Summary ---")
    print(f"Video:              {summary.video_path} ({summary.width}x{summary.height})")
    print(f"FPS / Total frames: {summary.fps:.2f} / {summary.total_frames}")
    print(f"Sampling stride:    every {summary.frame_step} frame(s)")
    print(f"Frames sampled:     {summary.sampled_frames}")
    print(f"Frames with faces:  {summary.frames_with_faces}")
    print(f"Frames no face:     {summary.frames_without_faces}")
    print(f"Total face crops:   {summary.total_faces}")
    if summary.stopped_early:
        print(f"Note: Stopped early at --max-frames={args.max_frames}.")
    print(f"Raw frames dir:     {summary.frames_dir}")
    print(f"Face crops dir:     {summary.faces_dir}")
    print(f"Annotated dir:      {summary.visuals_dir}")


if __name__ == "__main__":
    main()