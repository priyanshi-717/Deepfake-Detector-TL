"""Run the Week 3A video analyzer from the project root or any directory."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

# Allows direct invocation: python scripts/test_week3.py --video clip.mp4
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video_analyzer import VideoAnalyzer


def _percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2%}"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test frame-level deepfake detection.")
    parser.add_argument("--video", type=Path, required=True, help="Path to a local video.")
    parser.add_argument(
        "--model",
        choices=("siglip2", "vit-v2", "vit-dima"),
        default="siglip2",
    )
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--padding", type=float, default=0.10)

    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video file not found: {args.video}")
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if not math.isfinite(args.padding) or args.padding < 0:
        parser.error("--padding must be a finite, non-negative number")
    return args


def main() -> int:
    args = _parse_args()

    try:
        from src.detector import DeepfakeDetector, MODEL_REGISTRY
        from src.face_extractor import FaceExtractor

        if args.model not in MODEL_REGISTRY:
            raise ValueError(f"Model not registered: {args.model}")

        # Match the constructor arguments used by the existing app loaders.
        extractor = FaceExtractor(min_confidence=0.5)
        detector = DeepfakeDetector(model_key=args.model)

        print(f"Model: {args.model} | Device: {detector.device}")

        def report_progress(current: int, total: int) -> None:
            print(f"Processed sampled frame {current}/{total}", flush=True)

        result = VideoAnalyzer().analyze_video(
            str(args.video.resolve()),
            extractor,
            detector,
            max_frames=args.max_frames,
            padding=args.padding,
            progress_callback=report_progress,
        )
    except Exception as exc:
        print(f"Video analysis failed: {exc}", file=sys.stderr)
        return 1

    metadata = result["metadata"]
    summary = result["summary"]

    print("\nVIDEO METADATA")
    print(f"FPS: {metadata['fps']:.2f}")
    print(f"Total frames: {metadata['total_frames']}")
    print(f"Duration: {metadata['duration_sec']:.2f} s")
    print(f"Sampled frames: {metadata['sampled_frames']}")

    print("\nTIMELINE")
    for frame in result["timeline"]:
        prefix = (
            f"Frame {frame['frame_index']:>6} | "
            f"{frame['timestamp_sec']:>7.2f} s | "
        )
        if frame["has_face"]:
            print(
                prefix
                + f"{frame['label']:>4} | "
                + f"Fake: {_percentage(frame['fake_prob'])} | "
                + f"Real: {_percentage(frame['real_prob'])}"
            )
        else:
            print(prefix + "No face detected")

    print("\nSUMMARY")
    print(f"Verdict: {summary['overall_verdict']}")
    print(f"Mean fake probability: {_percentage(summary['mean_fake_prob'])}")
    print(f"Peak fake probability: {_percentage(summary['max_fake_prob'])}")
    print(f"Minimum fake probability: {_percentage(summary['min_fake_prob'])}")
    print(f"Frames with faces: {summary['frames_with_faces']}")
    print(
        f"Suspicious frames: {summary['suspicious_frame_count']} "
        f"({_percentage(summary['suspicious_frame_ratio'])} of scored frames)"
    )
    if summary["peak_warning"]:
        print("Peak alert: at least one sampled frame scored 75% or higher; review it.")

    print("\nTOP 3 MOST SUSPICIOUS TIMESTAMPS")
    if not result["top_suspicious_faces"]:
        print("No scored faces.")
    for rank, face in enumerate(result["top_suspicious_faces"], start=1):
        print(
            f"{rank}. {face['timestamp_sec']:.2f} s "
            f"(frame {face['frame_index']}) | Fake: {_percentage(face['fake_prob'])}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
