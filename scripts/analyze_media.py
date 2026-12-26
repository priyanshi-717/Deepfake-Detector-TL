"""CLI tool for running deepfake inference on a single image or video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import MODEL_REGISTRY
from src.face_detector import FaceExtractor, open_rgb_image
from src.pipeline import DeepfakeAnalyzer
from src.video_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze an image or video for deepfake cues.")
    parser.add_argument("input_path", help="Path to an image or video file.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["community_vit", "siglip_v1"],
        help=f"Model keys ({', '.join(MODEL_REGISTRY.keys())}) or HuggingFace repo IDs.",
    )
    parser.add_argument("--num-frames", type=int, default=16, help="Frames to sample for videos.")
    parser.add_argument(
        "--aggregation",
        choices=["top_k_mean", "mean", "max"],
        default="top_k_mean",
        help="Video score aggregation method.",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Fake probability threshold.")
    parser.add_argument("--margin", type=float, default=0.35, help="Face crop padding ratio.")
    parser.add_argument(
        "--backend",
        choices=["auto", "mediapipe", "haar"],
        default="auto",
        help="Face detection backend.",
    )
    parser.add_argument(
        "--include-forensics",
        action="store_true",
        help="Include frequency and sharpness forensics metrics in image output.",
    )
    parser.add_argument(
        "--fallback-full-frame",
        action="store_true",
        help="Score the full frame when a face detector finds no bounding box.",
    )
    parser.add_argument("--device", default=None, help="Torch device override (cpu/mps/cuda).")
    parser.add_argument("--json-out", default=None, help="Optional path to save JSON report.")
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

    with FaceExtractor(backend=args.backend, margin_ratio=args.margin) as extractor:
        analyzer = DeepfakeAnalyzer(
            model_keys=args.models,
            face_extractor=extractor,
            threshold=args.threshold,
            device=args.device,
        )

        if suffix in IMAGE_EXTENSIONS:
            result = analyzer.analyze_image(
                open_rgb_image(input_path),
                fallback_to_full_frame=args.fallback_full_frame,
                include_forensics=args.include_forensics,
            )
            face_records = []
            for f in result.faces:
                record: dict = {
                    "face_index": f.face_index,
                    "backend": f.backend,
                    "verdict": f.verdict,
                    "fake_probability": f.fake_probability,
                    "models": {
                        k: {
                            "label": pred.label,
                            "fake_probability": pred.fake_probability,
                            "raw_scores": pred.raw_scores,
                        }
                        for k, pred in f.predictions.items()
                    },
                }
                if args.include_forensics and f.forensics is not None:
                    record["forensics"] = {
                        "high_freq_ratio": f.forensics.high_freq_ratio,
                        "center_sharpness": f.forensics.center_sharpness,
                        "border_sharpness": f.forensics.border_sharpness,
                        "boundary_sharpness_ratio": f.forensics.boundary_sharpness_ratio,
                        "noise_residual_std": f.forensics.noise_residual_std,
                        "crop_resolution": list(f.forensics.crop_resolution),
                        "interpretation_hint": f.forensics.interpretation_hint,
                    }
                face_records.append(record)

            payload = {
                "media_type": "image",
                "input": str(input_path),
                "verdict": result.verdict,
                "fake_probability": result.fake_probability,
                "real_probability": result.real_probability,
                "used_full_frame_fallback": result.used_full_frame_fallback,
                "model_summaries": result.model_summaries,
                "faces": face_records,
            }
        else:
            result = analyzer.analyze_video(
                input_path,
                num_frames=args.num_frames,
                aggregation_mode=args.aggregation,
                fallback_to_full_frame=args.fallback_full_frame,
            )
            payload = {
                "media_type": "video",
                "input": str(input_path),
                "verdict": result.verdict,
                "fake_probability": result.fake_probability,
                "real_probability": result.real_probability,
                "aggregation_mode": result.aggregation_mode,
                "sampled_frame_count": result.sampled_frame_count,
                "analyzed_frame_count": result.analyzed_frame_count,
                "faces_detected_frame_count": result.faces_detected_frame_count,
                "duration_truncated": result.duration_truncated,
                "score_std": result.score_std,
                "max_frame_delta": result.max_frame_delta,
                "box_jitter": result.box_jitter,
                "model_summaries": result.model_summaries,
                "frames": [
                    {
                        "frame_index": fr.frame_index,
                        "timestamp_seconds": fr.timestamp_seconds,
                        "verdict": fr.verdict,
                        "fake_probability": fr.fake_probability,
                    }
                    for fr in result.frame_results
                ],
            }

    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
