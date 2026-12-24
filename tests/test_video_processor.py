"""Check frame extraction without depending on previously generated frames.

Sample input, when you want the real-video check:
    data/input/example_video.mp4

Run from the repository root:
    python tests/test_video_processor.py
    python tests/test_video_processor.py --video path/to/video.mp4
"""

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.video_processor import extract_frames

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "input" / "example_video.mp4"


def fail(message: str) -> None:
    """Print a failure and stop the script."""
    print(f"FAIL: {message}")
    raise SystemExit(1)


def check_invalid_inputs(output_dir: Path) -> None:
    """Checks that do not need a readable video."""
    try:
        extract_frames(PROJECT_ROOT / "data" / "input" / "missing_video.mp4", output_dir)
    except FileNotFoundError as exc:
        print(f"PASS: missing video raised FileNotFoundError: {exc}")
    else:
        fail("missing video did not raise FileNotFoundError")

    try:
        extract_frames(DEFAULT_VIDEO, output_dir, frames_per_second=0)
    except ValueError as exc:
        print(f"PASS: non-positive frame rate raised ValueError: {exc}")
    else:
        fail("frames_per_second=0 did not raise ValueError")

    unreadable = output_dir / "unreadable.mp4"
    unreadable.write_bytes(b"this is not a video")
    (output_dir / "frame_00004.jpg").write_bytes(b"keep-me")
    (output_dir / "notes.txt").write_text("keep", encoding="utf-8")
    try:
        extract_frames(unreadable, output_dir)
    except ValueError as exc:
        print(f"PASS: unreadable video raised ValueError: {exc}")
    else:
        fail("unreadable video did not raise ValueError")
    if (output_dir / "frame_00004.jpg").read_bytes() != b"keep-me":
        fail("unreadable video removed an existing extracted frame")
    if (output_dir / "notes.txt").read_text(encoding="utf-8") != "keep":
        fail("unreadable video removed an unrelated file")
    print("PASS: unreadable video left existing output files in place")


def check_video(video_path: Path) -> None:
    """Extract frames from a real video into a temporary directory."""
    if not video_path.is_file():
        fail(
            f"Sample video not found: {video_path}. "
            "Place a video at data/input/example_video.mp4 or pass --video."
        )

    with tempfile.TemporaryDirectory(prefix="frame-extract-") as temporary:
        output_dir = Path(temporary) / "frames"
        result = extract_frames(video_path, output_dir, frames_per_second=1.0)
        saved_paths = [Path(path) for path in result["saved_frame_paths"]]
        written = sorted(output_dir.glob("frame_*.jpg"))
        print("Extraction result:")
        for key in (
            "video_path",
            "output_dir",
            "fps",
            "total_frames",
            "duration_seconds",
            "frame_interval",
            "saved_frames",
        ):
            print(f"  {key}: {result[key]}")
        if result["saved_frames"] != len(saved_paths) or saved_paths != written:
            fail(
                "saved_frames, saved_frame_paths, and files on disk do not match: "
                f"{result['saved_frames']} vs {len(saved_paths)} vs {len(written)}"
            )
        if result["saved_frames"] <= 0:
            fail("video opened but no frames were saved")
        print(f"PASS: extracted {result['saved_frames']} frame(s) from {video_path.name}")


def main(argv: list[str] | None = None) -> int:
    """Run the frame-extraction checks."""
    parser = argparse.ArgumentParser(description="Check video frame extraction.")
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO),
        help="Input video. Defaults to data/input/example_video.mp4.",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="frame-invalid-") as temporary:
        check_invalid_inputs(Path(temporary))
    check_video(Path(args.video))
    print("video processor checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
