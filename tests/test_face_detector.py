"""Check face detection without depending on previously extracted frames.

The sample video check reads a frame directly from the video. Default sample:
    data/input/example_video.mp4

The BlazeFace model must be available for the no-face and sample-frame checks:
    models/blaze_face_short_range.tflite

Run from the repository root:
    python tests/test_face_detector.py
    python tests/test_face_detector.py --video path/to/video.mp4
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_cropper import clamp_face_box
from src.face_detector import DEFAULT_MODEL_PATH, detect_faces

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "input" / "example_video.mp4"


def fail(message: str) -> None:
    """Print a failure and stop the script."""
    print(f"FAIL: {message}")
    raise SystemExit(1)


def read_sampled_frame(video_path: Path, saved_index: int) -> np.ndarray:
    """Return the frame `extract_frames` would save at `saved_index`.

    This reads the video directly. It does not use a previously extracted JPG.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        fail(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fail(f"Invalid FPS ({fps}) for {video_path}")
        interval = max(1, round(fps / 1.0))
        target = saved_index * interval
        frame = None
        for index in range(target + 1):
            ok, current = capture.read()
            if not ok:
                fail(
                    f"Could not read source frame {index} "
                    f"(extracted frame {saved_index}) from {video_path}"
                )
            frame = current
    finally:
        capture.release()
    if frame is None:
        fail(f"No frame was read from {video_path}")
    return frame


def check_invalid_inputs() -> None:
    """Checks that fail before a model inference."""
    try:
        detect_faces("not-an-image")  # type: ignore[arg-type]
    except TypeError as exc:
        print(f"PASS: non-array image raised TypeError: {exc}")
    else:
        fail("non-array image did not raise TypeError")

    try:
        detect_faces(np.zeros((8, 8), dtype=np.uint8))
    except ValueError as exc:
        print(f"PASS: grayscale image raised ValueError: {exc}")
    else:
        fail("grayscale image did not raise ValueError")

    try:
        detect_faces(np.zeros((8, 8, 3), dtype=np.uint8), min_detection_confidence=2)
    except ValueError as exc:
        print(f"PASS: invalid confidence raised ValueError: {exc}")
    else:
        fail("invalid confidence did not raise ValueError")


def check_missing_model() -> None:
    """A missing model path must fail before detection."""
    missing_model = PROJECT_ROOT / "models" / "missing_blaze_face.tflite"
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    try:
        detect_faces(image, model_path=missing_model)
    except FileNotFoundError as exc:
        print(f"PASS: missing model raised FileNotFoundError: {exc}")
    else:
        fail("missing model did not raise FileNotFoundError")


def check_no_faces() -> None:
    """A blank image should not produce a face when the real model is present."""
    if not DEFAULT_MODEL_PATH.is_file():
        fail(
            "BlazeFace model not found at "
            f"{DEFAULT_MODEL_PATH}. Download blaze_face_short_range.tflite "
            "into models/ before running the no-face check."
        )
    faces = detect_faces(np.zeros((96, 96, 3), dtype=np.uint8))
    print(f"Blank image faces: {len(faces)}")
    if faces:
        fail(f"blank image unexpectedly returned detections: {faces}")
    print("PASS: blank image produced no faces")


def check_video_frame(video_path: Path) -> None:
    """Detect faces on one frame read directly from the sample video."""
    if not video_path.is_file():
        fail(
            f"Sample video not found: {video_path}. "
            "Place a video at data/input/example_video.mp4 or pass --video."
        )
    if not DEFAULT_MODEL_PATH.is_file():
        fail(f"BlazeFace model not found at {DEFAULT_MODEL_PATH}.")

    # Extracted frame 40 matches the earlier manual check on example_video.mp4.
    frame = read_sampled_frame(video_path, saved_index=40)
    faces = detect_faces(frame)
    print(f"Faces detected on extracted frame 40 of {video_path.name}: {len(faces)}")
    for face in faces:
        clamped = clamp_face_box(frame.shape, face)
        print(f"  raw={face} clamped={clamped}")
        if clamped is None:
            fail(f"detector returned a box that cannot be clamped: {face}")
    print("PASS: sample frame detection finished")


def main(argv: list[str] | None = None) -> int:
    """Run the face-detection checks."""
    parser = argparse.ArgumentParser(description="Check BlazeFace face detection.")
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO),
        help="Input video. Defaults to data/input/example_video.mp4.",
    )
    args = parser.parse_args(argv)

    check_invalid_inputs()
    check_missing_model()
    check_no_faces()
    check_video_frame(Path(args.video))
    print("face detector checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
