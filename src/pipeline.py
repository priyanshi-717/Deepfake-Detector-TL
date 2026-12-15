import cv2
import argparse
from pathlib import Path

from frame_extraction import extract_frames
from face_detection import create_detector, extract_faces


def run_pipeline(video_path, model_path, output_dir, num_frames=10):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frames = extract_frames(video_path, num_frames)

    detector = create_detector(model_path)

    total_faces = 0

    try:
        for index, frame in frames:

            faces = extract_faces(frame, detector)

            for i, face in enumerate(faces):

                filename = output_dir / f"frame_{index}_face_{i}.png"

                if not cv2.imwrite(str(filename), face):
                    raise RuntimeError(f"Unable to save {filename}")

                total_faces += 1

            print(f"Frame {index}: {len(faces)} face(s) detected")

    finally:
        detector.close()

    print("Total frames processed:", len(frames))
    print("Total faces saved:", total_faces)
    print("Output directory:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="output_faces")
    parser.add_argument("--num_frames", type=int, default=10)

    args = parser.parse_args()

    run_pipeline(
        args.video,
        args.model,
        args.output,
        args.num_frames
    )
