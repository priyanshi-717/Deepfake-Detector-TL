"""Check the integrated pipeline, including isolation and repeated runs.

Invalid-path, no-face, repeated-run, and output-isolation checks use temporary
files and do not need data/input/example_video.mp4. The final check runs the
CLI on the sample video when it is present.

Sample input:
    data/input/example_video.mp4

Run from the repository root:
    python tests/test_pipeline.py
    python tests/test_pipeline.py --video path/to/video.mp4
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

from src.face_detector import DEFAULT_MODEL_PATH
from src.pipeline import DEFAULT_OUTPUT_ROOT
from src.pipeline import main as pipeline_main
from src.pipeline import process_video, video_output_directories

DEFAULT_VIDEO = PROJECT_ROOT / "data" / "input" / "example_video.mp4"


def fail(message: str) -> None:
    """Print a failure and stop the script."""
    print(f"FAIL: {message}")
    raise SystemExit(1)


def write_video(path: Path, frame_count: int, fps: float = 5.0) -> None:
    """Write a short color video with no faces."""
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (32, 24),
    )
    if not writer.isOpened():
        fail(f"Could not create synthetic video: {path}")
    try:
        for index in range(frame_count):
            frame = np.full((24, 32, 3), (index * 25) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def owned_frames(directory: Path) -> list[str]:
    """Return pipeline frame names currently in a directory."""
    if not directory.exists():
        return []
    return sorted(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.name.startswith("frame_") and path.suffix == ".jpg"
        and "_face_" not in path.name
    )


def check_invalid_paths(temp_dir: Path) -> None:
    """Missing and unreadable videos must fail without creating output."""
    missing = temp_dir / "missing.mp4"
    output_root = temp_dir / "invalid-out"
    try:
        process_video(
            missing,
            output_root / "missing" / "01_frames",
            output_root / "missing" / "02_detected_faces",
            output_root / "missing" / "03_cropped_faces",
        )
    except FileNotFoundError as exc:
        print(f"PASS: missing video raised FileNotFoundError: {exc}")
    else:
        fail("missing video did not raise FileNotFoundError")
    if output_root.exists():
        fail("missing video created an output directory")

    unreadable = temp_dir / "unreadable.mp4"
    unreadable.write_bytes(b"not a video")
    exit_code = pipeline_main(["--input", str(unreadable), "--output", str(output_root)])
    if exit_code != 1:
        fail(f"unreadable video returned exit code {exit_code}, expected 1")
    if output_root.exists():
        fail("unreadable video created an output directory")
    print("PASS: unreadable video returned exit code 1 and created no output")


def check_repeated_runs_and_isolation(temp_dir: Path) -> None:
    """A shorter rerun must not keep stale frames, and videos stay separated."""
    if not DEFAULT_MODEL_PATH.is_file():
        fail(f"BlazeFace model not found at {DEFAULT_MODEL_PATH}.")

    output_root = temp_dir / "runs"
    alpha = temp_dir / "alpha.mp4"
    beta = temp_dir / "beta.mp4"

    # Verify default output convention uses data/output/runs/<video_stem>/.
    default_alpha = video_output_directories(alpha)
    default_beta = video_output_directories(beta)
    expected_alpha_default = DEFAULT_OUTPUT_ROOT / "alpha"
    expected_beta_default = DEFAULT_OUTPUT_ROOT / "beta"
    if default_alpha["root"] != expected_alpha_default:
        fail(f"unexpected default alpha output dir: {default_alpha['root']}")
    if default_beta["root"] != expected_beta_default:
        fail(f"unexpected default beta output dir: {default_beta['root']}")
    if default_alpha["root"] == default_beta["root"]:
        fail("two videos resolved to the same default output directory")
    print("PASS: default output directories follow data/output/runs/<video_stem>/")

    # Verify explicit --output is used directly without nesting <video_stem>.
    alpha_target = output_root / "custom_alpha"
    beta_target = output_root / "custom_beta"
    alpha_dirs = video_output_directories(alpha, alpha_target)
    if alpha_dirs["root"] != alpha_target:
        fail(f"custom --output nested extra directory: {alpha_dirs['root']}")
    print("PASS: custom --output is used directly without extra video-name nesting")

    write_video(alpha, frame_count=15, fps=5.0)  # 3 seconds -> 3 frames at 1 fps
    for directory in (alpha_dirs["frames"], alpha_dirs["detected"], alpha_dirs["cropped"]):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "notes.txt").write_text("keep", encoding="utf-8")
    (alpha_dirs["frames"] / "frame_00099.jpg").write_bytes(b"stale-frame")
    (alpha_dirs["detected"] / "frame_00099.jpg").write_bytes(b"stale-detected")
    (alpha_dirs["cropped"] / "frame_00099_face_000.jpg").write_bytes(b"stale-crop")
    (alpha_dirs["cropped"] / "face_000.jpg").write_bytes(b"user-file")

    exit_code = pipeline_main(["--input", str(alpha), "--output", str(alpha_target)])
    if exit_code != 0:
        fail(f"custom output CLI run for alpha exited {exit_code}")
    if (alpha_target / "alpha").exists():
        fail("custom --output unexpectedly created nested alpha/ folder")
    if owned_frames(alpha_dirs["frames"]) != [
        "frame_00000.jpg",
        "frame_00001.jpg",
        "frame_00002.jpg",
    ]:
        fail(f"unexpected frames after first run: {owned_frames(alpha_dirs['frames'])}")
    if (alpha_dirs["cropped"] / "frame_00099_face_000.jpg").exists():
        fail("stale crop from a previous run was not removed")
    if (alpha_dirs["cropped"] / "face_000.jpg").read_bytes() != b"user-file":
        fail("pipeline removed a file it does not own")
    for directory in (alpha_dirs["frames"], alpha_dirs["detected"], alpha_dirs["cropped"]):
        if (directory / "notes.txt").read_text(encoding="utf-8") != "keep":
            fail(f"pipeline removed notes.txt from {directory}")
    print("PASS: first synthetic CLI run wrote directly to --output, removed stale files, and kept unrelated files")

    write_video(alpha, frame_count=5, fps=5.0)  # 1 second -> 1 frame at 1 fps
    second = process_video(
        alpha,
        alpha_dirs["frames"],
        alpha_dirs["detected"],
        alpha_dirs["cropped"],
    )
    print(f"Synthetic second run: {second}")
    if owned_frames(alpha_dirs["frames"]) != ["frame_00000.jpg"]:
        fail(f"shorter rerun left stale frames: {owned_frames(alpha_dirs['frames'])}")
    if owned_frames(alpha_dirs["detected"]) != ["frame_00000.jpg"]:
        fail(f"shorter rerun left stale annotations: {owned_frames(alpha_dirs['detected'])}")
    if (alpha_dirs["frames"] / "notes.txt").exists() is False:
        fail("shorter rerun removed notes.txt")
    print("PASS: shorter rerun did not keep stale frames")

    write_video(beta, frame_count=10, fps=5.0)
    beta_dirs = video_output_directories(beta, beta_target)
    exit_code = pipeline_main(["--input", str(beta), "--output", str(beta_target)])
    if exit_code != 0:
        fail(f"custom output CLI run for beta exited {exit_code}")
    if alpha_dirs["root"] == beta_dirs["root"]:
        fail("two videos resolved to the same output directory")
    if not (alpha_dirs["frames"] / "frame_00000.jpg").is_file():
        fail("processing beta removed alpha's extracted frame")
    if len(owned_frames(beta_dirs["frames"])) != 2:
        fail(f"unexpected beta frames: {owned_frames(beta_dirs['frames'])}")
    print("PASS: alpha and beta outputs stayed isolated")


def check_sample_video(video_path: Path) -> None:
    """Run the CLI on the sample video into data/output/runs/<stem>/."""
    if not video_path.is_file():
        fail(
            f"Sample video not found: {video_path}. "
            "Place a video at data/input/example_video.mp4 or pass --video."
        )
    exit_code = pipeline_main(["--input", str(video_path)])
    if exit_code != 0:
        fail(f"sample pipeline exited {exit_code}")

    directories = video_output_directories(video_path)
    expected_root = DEFAULT_OUTPUT_ROOT / video_path.stem
    if directories["root"] != expected_root:
        fail(f"unexpected sample output directory: {directories['root']}")
    frames = owned_frames(directories["frames"])
    detected = owned_frames(directories["detected"])
    crops = sorted(path.name for path in directories["cropped"].glob("frame_*_face_*.jpg"))
    print(f"Sample frames on disk: {len(frames)}")
    print(f"Sample annotated frames on disk: {len(detected)}")
    print(f"Sample crops on disk: {len(crops)}")
    if frames != detected:
        fail("annotated frames do not match extracted frames")
    if len(crops) != len(set(crops)):
        fail("crop filenames are not unique")
    print("PASS: sample pipeline outputs match data/output/runs/<stem>/")


def main(argv: list[str] | None = None) -> int:
    """Run the pipeline checks."""
    parser = argparse.ArgumentParser(description="Check the Week 1 video pipeline.")
    parser.add_argument(
        "--video",
        default=str(DEFAULT_VIDEO),
        help="Sample video for the full CLI check. Defaults to data/input/example_video.mp4.",
    )
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="pipeline-check-") as temporary:
        temp_dir = Path(temporary)
        check_invalid_paths(temp_dir)
        check_repeated_runs_and_isolation(temp_dir)
    check_sample_video(Path(args.video))
    print("pipeline checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
