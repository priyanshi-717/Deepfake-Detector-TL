"""
Week 1 verification script:
Tests face extraction on an image and/or a short video and saves cropped faces
into data/outputs/ so you can visually inspect them in VS Code.
"""

import argparse
from pathlib import Path
import sys

import cv2

# Allow importing from src/ when running this script directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.face_extractor import FaceExtractor


def test_image(extractor: FaceExtractor, image_path: str, out_dir: Path) -> None:
    bgr = cv2.imread(image_path)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    faces = extractor.extract_faces_from_image(rgb)
    print(f"[IMAGE] {image_path} -> Detected {len(faces)} face(s)")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Save annotated image showing detected boxes
    annotated_rgb = extractor.draw_boxes(rgb, faces)
    annotated_path = out_dir / "annotated_image.jpg"
    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

    for i, face in enumerate(faces, start=1):
        crop_path = out_dir / f"image_face_{i}.jpg"
        face["crop"].save(crop_path)
        print(
            f"  Face {i}: confidence={face['confidence']:.3f}, "
            f"bbox={face['bbox']}, saved -> {crop_path}"
        )


def test_video(extractor: FaceExtractor, video_path: str, out_dir: Path, max_frames: int) -> None:
    frame_results, meta = extractor.extract_faces_from_video(video_path, max_frames=max_frames)
    print(f"\n[VIDEO] {video_path}")
    print(
        f"  Metadata: {meta['total_frames']} frames | {meta['fps']} FPS | "
        f"{meta['duration_sec']}s | sampled {meta['sampled_frames']} frames"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for item in frame_results:
        num_faces = len(item["faces"])
        print(
            f"  t={item['timestamp_sec']:5.2f}s (frame {item['frame_index']:4d}) "
            f"-> {num_faces} face(s)"
        )
        if num_faces > 0:
            top_face = item["faces"][0]
            crop_path = out_dir / f"video_frame_{item['frame_index']}_face1.jpg"
            top_face["crop"].save(crop_path)
            saved += 1

    print(f"  Saved {saved} cropped video face(s) into {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Week 1 face extraction pipeline.")
    parser.add_argument("--image", type=str, help="Path to a sample image (.jpg/.png)")
    parser.add_argument("--video", type=str, help="Path to a sample short video (.mp4)")
    parser.add_argument("--max-frames", type=int, default=8, help="Max video frames to sample")
    args = parser.parse_args()

    if not args.image and not args.video:
        print("Provide --image <path> and/or --video <path>.")
        return

    out_dir = PROJECT_ROOT / "data" / "outputs"
    extractor = FaceExtractor(min_confidence=0.5)
    try:
        if args.image:
            test_image(extractor, args.image, out_dir)
        if args.video:
            test_video(extractor, args.video, out_dir, args.max_frames)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()