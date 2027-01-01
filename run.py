"""Week 1 CLI: Video -> Frame Extraction -> Face Detection -> Face Cropping."""

import argparse
from pathlib import Path
import cv2

from src.frames import extract_frames, get_video_info
from src.face_detect import (
    create_face_detector,
    crop_face,
    detect_faces,
    draw_face_boxes,
    select_largest_face,
)


def run_pipeline(
    video_path: Path,
    out_root: Path,
    mode: str = "even",
    num_frames: int = 16,
    step: int | None = None,
    min_confidence: float = 0.6,
    margin: float = 0.25,
    size: int = 224,
    keep_largest_only: bool = False,
) -> dict:
    """Run the Week 1 pipeline on a single video file."""
    info = get_video_info(video_path)
    stem = video_path.stem
    frames_dir = out_root / "frames" / stem
    faces_dir = out_root / "faces" / stem
    annotated_dir = out_root / "screenshots" / stem
    faces_dir.mkdir(parents=True, exist_ok=True)
    annotated_dir.mkdir(parents=True, exist_ok=True)

    saved_frames = extract_frames(
        video_path=video_path,
        out_dir=frames_dir,
        mode=mode,
        step=step,
        num_frames=num_frames,
    )

    detector = create_face_detector(min_confidence=min_confidence)
    frames_with_faces = 0
    frames_without_faces = 0
    total_faces_saved = 0

    try:
        for frame_idx, frame_path in saved_frames:
            frame_bgr = cv2.imread(str(frame_path))
            detections = detect_faces(frame_bgr, detector)

            if not detections:
                frames_without_faces += 1
                continue

            frames_with_faces += 1
            annotated = draw_face_boxes(frame_bgr, detections)
            cv2.imwrite(str(annotated_dir / f"annotated_{frame_idx:05d}.jpg"), annotated)

            chosen = [select_largest_face(detections)] if keep_largest_only else detections
            for face_i, det in enumerate(chosen):
                if det is None:
                    continue
                cropped = crop_face(frame_bgr, det[:4], margin=margin, size=size)
                if cropped is not None:
                    face_out = faces_dir / f"frame_{frame_idx:05d}_face_{face_i}.jpg"
                    cv2.imwrite(str(face_out), cropped)
                    total_faces_saved += 1
    finally:
        detector.close()

    return {
        "video": str(video_path),
        "fps": info["fps"],
        "frames_extracted": len(saved_frames),
        "frames_with_faces": frames_with_faces,
        "frames_without_faces": frames_without_faces,
        "faces_saved": total_faces_saved,
        "faces_dir": str(faces_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Week 1 Deepfake Pipeline: Video -> Saved Faces")
    parser.add_argument("--video", required=True, type=Path, help="Path to input video")
    parser.add_argument("--out", default=Path("outputs"), type=Path, help="Output root directory")
    parser.add_argument("--mode", default="even", choices=["1fps", "fixed", "even"], help="Frame sampling mode")
    parser.add_argument("--num-frames", default=16, type=int, help="Number of frames when mode=even")
    parser.add_argument("--step", default=12, type=int, help="Frame step when mode=fixed")
    parser.add_argument("--min-conf", default=0.6, type=float, help="Minimum face detection confidence")
    parser.add_argument("--margin", default=0.25, type=float, help="Face crop margin fraction")
    parser.add_argument("--size", default=224, type=int, help="Output square face size")
    parser.add_argument("--largest-only", action="store_true", help="Save only the largest face per frame")
    args = parser.parse_args()

    stats = run_pipeline(
        video_path=args.video,
        out_root=args.out,
        mode=args.mode,
        num_frames=args.num_frames,
        step=args.step,
        min_confidence=args.min_conf,
        margin=args.margin,
        size=args.size,
        keep_largest_only=args.largest_only,
    )
    print("Pipeline complete:")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
