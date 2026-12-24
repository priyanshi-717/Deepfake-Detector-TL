"""Check face cropping on a synthetic image, plus one optional video frame.

Synthetic checks do not need a video, a model, or previously saved frames.
When data/input/example_video.mp4 and the BlazeFace model are present, the script
also detects and crops one frame read directly from that video.

Run from the repository root:
    python tests/test_face_cropper.py
    python tests/test_face_cropper.py --video path/to/video.mp4
"""

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.face_cropper import clamp_face_box, crop_faces
from src.face_detector import DEFAULT_MODEL_PATH, detect_faces

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "input" / "example_video.mp4"


def fail(message: str) -> None:
    """Print a failure and stop the script."""
    print(f"FAIL: {message}")
    raise SystemExit(1)


def check_synthetic() -> None:
    """Crop known boxes, including boxes that extend outside the image."""
    image = np.zeros((40, 50, 3), dtype=np.uint8)
    image[:, :] = (20, 40, 60)
    faces = [
        {"x": -5, "y": 4, "width": 15, "height": 10},
        {"x": 30, "y": 10, "width": 12, "height": 8},
        {"x": 200, "y": 200, "width": 4, "height": 4},
        {"width": 4},
        {"x": 1, "y": 1, "width": 0, "height": 8},
    ]
    expected = clamp_face_box(image.shape, faces[0])
    if expected != (0, 4, 10, 14):
        fail(f"unexpected clamped box: {expected}")

    with tempfile.TemporaryDirectory(prefix="face-crop-") as temporary:
        output_dir = Path(temporary)
        empty = crop_faces(image, [], output_dir)
        if empty:
            fail(f"empty face list saved files: {empty}")
        print("PASS: no faces saved no crops")

        saved = crop_faces(image, faces, output_dir, prefix="crop")
        names = [path.name for path in saved]
        print(f"Synthetic crops: {names}")
        if names != ["crop_000.jpg", "crop_001.jpg"]:
            fail(f"unexpected crop names: {names}")
        first = cv2.imread(str(saved[0]))
        second = cv2.imread(str(saved[1]))
        if first is None or second is None:
            fail("saved crops could not be read back")
        if first.shape[:2] != (10, 10):
            fail(f"clamped crop had shape {first.shape[:2]}, expected (10, 10)")
        if second.shape[:2] != (8, 12):
            fail(f"inside crop had shape {second.shape[:2]}, expected (8, 12)")
        print("PASS: crops match clamped boxes and have unique names")

    try:
        crop_faces("not-an-image", [], Path("unused"))  # type: ignore[arg-type]
    except TypeError as exc:
        print(f"PASS: non-array image raised TypeError: {exc}")
    else:
        fail("non-array image did not raise TypeError")


def check_video_frame(video_path: Path) -> None:
    """Detect and crop one frame read directly from the sample video."""
    if not video_path.is_file():
        fail(
            f"Sample video not found: {video_path}. "
            "Place a video at data/input/example_video.mp4 or pass --video."
        )
    if not DEFAULT_MODEL_PATH.is_file():
        fail(f"BlazeFace model not found at {DEFAULT_MODEL_PATH}.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        fail(f"Could not open video: {video_path}")
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            fail(f"Invalid FPS ({fps}) for {video_path}")
        # Same 1 fps sample that extract_frames saves as frame_00040.jpg.
        target = 40 * max(1, round(fps / 1.0))
        frame = None
        for index in range(target + 1):
            ok, current = capture.read()
            if not ok:
                fail(f"Could not read source frame {index} from {video_path}")
            frame = current
    finally:
        capture.release()

    faces = detect_faces(frame)
    with tempfile.TemporaryDirectory(prefix="face-crop-video-") as temporary:
        saved = crop_faces(frame, faces, Path(temporary), prefix="frame_00040_face")
    print(f"Detected faces: {len(faces)}")
    print(f"Saved crops: {len(saved)}")
    for path in saved:
        print(f"  {path.name}")
    if len(saved) > len(faces):
        fail("saved more crops than detected faces")
    print("PASS: sample frame crop finished")


def main(argv: list[str] | None = None) -> int:
    """Run the face-cropping checks."""
    parser = argparse.ArgumentParser(description="Check face cropping.")
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO),
        help="Input video. Defaults to data/input/example_video.mp4.",
    )
    args = parser.parse_args(argv)

    check_synthetic()
    check_video_frame(Path(args.video))
    print("face cropper checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
