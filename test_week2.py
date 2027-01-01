import argparse
import sys

from src.detector import DeepfakeDetector
from src.pipeline import analyze_media, resolve_media_type


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end deepfake detection on an image or video."
    )
    parser.add_argument("--input", required=True, help="Path to an image or video file.")
    parser.add_argument(
        "--frames",
        type=int,
        default=12,
        help="Number of evenly spaced frames to sample from a video (default: 12).",
    )
    parser.add_argument(
        "--model",
        default="dima806/deepfake_vs_real_image_detection",
        help="HuggingFace model ID (default: dima806/deepfake_vs_real_image_detection).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Fake probability threshold between 0 and 1 (default: 0.5).",
    )
    parser.add_argument(
        "--strategy",
        default="hybrid",
        choices=["mean", "max", "hybrid"],
        help="Frame score aggregation strategy (default: hybrid).",
    )
    return parser.parse_args()


def print_report(result: dict) -> None:
    print(f"Input: {result['input_path']}")
    print(f"Media type: {result['media_type']}")
    print(f"Model: {result['model_name']}")
    print(
        "Frames: "
        f"sampled={result['frames_sampled']}, "
        f"analyzed={result['frames_analyzed']}, "
        f"skipped={result['frames_without_face']}"
    )

    if result["per_frame_results"]:
        print("\nPer-frame predictions:")
        for item in result["per_frame_results"]:
            print(
                f"  Frame {item['frame_index']:02d}: "
                f"{item['label']} (fake_prob={item['fake_prob']:.4f})"
            )

    print("\nSummary:")
    print(f"  Strategy: {result['strategy']} (threshold={result['threshold']})")
    print(f"  Verdict: {result['verdict']}")
    print(f"  Confidence: {result['confidence']:.4f}")
    print(f"  Inference time: {result['inference_time_sec']:.4f}s")


def main() -> int:
    args = parse_args()
    try:
        path, _ = resolve_media_type(args.input)
        detector = DeepfakeDetector(model_name=args.model)
        result = analyze_media(
            path,
            detector=detector,
            num_frames=args.frames,
            threshold=args.threshold,
            strategy=args.strategy,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_report(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
