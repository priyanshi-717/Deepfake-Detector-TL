"""Week 1 pipeline: video -> frames -> face detection -> square face crops.

Run from the project root:
    python src/face_pipeline.py data/samples/face-demographics-walking.mp4
    python src/face_pipeline.py my_video.mp4 --every 0.5

Results go to outputs/<video name>/frames, /boxes and /faces.
Every step is explained in notebooks/week1_pipeline.ipynb.
"""
import argparse
import shutil
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from download_assets import fetch

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "blaze_face_short_range.tflite"
OUTPUT_DIR = ROOT / "outputs"
FACE_SIZE = 224          # input size most pre-trained CNNs and ViTs expect


# ---------- 1. Video -> frames ----------

def extract_frames(video_path, every_seconds=1.0):
    """Return [(frame_number, BGR image), ...], one frame every `every_seconds`."""
    video = cv2.VideoCapture(str(video_path))
    if not video.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = video.get(cv2.CAP_PROP_FPS) or 25          # some files do not store the fps
    step = max(1, round(fps * every_seconds))        # keep 1 frame out of every `step`

    frames, number = [], 0
    while video.grab():                              # step to the next frame, False at the end
        if number % step == 0:
            ok, frame = video.retrieve()             # only turn the frames we keep into pictures
            if ok:
                frames.append((number, frame))
        number += 1
    video.release()
    return frames


# ---------- 2. Face detection ----------

def load_detector(min_confidence=0.5):
    """Load MediaPipe's BlazeFace model. Downloads it (230 KB) the first time."""
    try:
        fetch(MODEL_PATH.relative_to(ROOT).as_posix())
    except OSError as error:
        raise FileNotFoundError("Face model missing and the download failed. Check your internet connection.") from error
    # Passing the bytes (not the path) avoids Windows path problems.
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL_PATH.read_bytes()),
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def _detect_once(detector, rgb, x_offset=0):
    """Run the model on one image. Returns [(x, y, w, h, score), ...]."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb.copy())
    faces = []
    for detection in detector.detect(image).detections:
        box = detection.bounding_box
        faces.append((box.origin_x + x_offset, box.origin_y, box.width, box.height,
                      detection.categories[0].score))
    return faces


def iou(a, b):
    """Overlap of two boxes: 0 = do not touch, 1 = identical."""
    overlap_w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    overlap_h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if overlap_w <= 0 or overlap_h <= 0:
        return 0.0
    overlap = overlap_w * overlap_h
    return overlap / (a[2] * a[3] + b[2] * b[3] - overlap)


def detect_faces(detector, frame_bgr, use_tiles=True):
    """Find faces in one frame. Returns [(x, y, w, h, score), ...], maybe empty.

    The model shrinks its input to 128x128, so small faces disappear in a wide
    frame. With use_tiles=True we also search overlapping square tiles, where the
    same face fills more of the picture.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    found = _detect_once(detector, rgb)

    height, width = rgb.shape[:2]
    if use_tiles and width > height:
        starts = list(range(0, width - height, height // 2)) + [width - height]
        for x in starts:
            found += _detect_once(detector, rgb[:, x:x + height], x_offset=x)

    # The same face can be found in several tiles: keep the most confident box.
    found.sort(key=lambda face: face[4], reverse=True)
    kept = []
    for face in found:
        if all(iou(face, other) < 0.3 for other in kept):
            kept.append(face)
    return kept


# ---------- 3. Cropping ----------

def square_crop_box(box, frame_width, frame_height, margin=0.5):
    """Grow a face box by `margin`, make it square, keep it inside the frame."""
    x, y, w, h = box[:4]
    side = round(max(w, h) * (1 + margin))
    side = min(side, frame_width, frame_height)      # cannot be bigger than the frame
    left = round(x + w / 2 - side / 2)               # same centre as the face box
    top = round(y + h / 2 - side / 2)
    left = min(max(left, 0), frame_width - side)     # slide back inside the frame
    top = min(max(top, 0), frame_height - side)
    return left, top, side


def crop_face(frame, box, size=FACE_SIZE, margin=0.5):
    """Cut one face out of the frame and resize it to size x size."""
    left, top, side = square_crop_box(box, frame.shape[1], frame.shape[0], margin)
    crop = frame[top:top + side, left:left + side]
    # INTER_AREA is best for shrinking, INTER_CUBIC for enlarging.
    method = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=method)


def draw_boxes(frame, faces):
    """Return a copy of the frame with a green box and score on every face."""
    picture = frame.copy()                           # never draw on the original
    for x, y, w, h, score in faces:
        cv2.rectangle(picture, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(picture, f"{score:.2f}", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    return picture


# ---------- 4. Everything together ----------

def run_pipeline(video_path, every_seconds=1.0, use_tiles=True):
    """Process one video, save all images, and return a summary dictionary."""
    video_path = Path(video_path)
    frames = extract_frames(video_path, every_seconds)

    out = OUTPUT_DIR / video_path.stem
    for name in ("frames", "boxes", "faces"):
        shutil.rmtree(out / name, ignore_errors=True)    # clear this video's old results
        (out / name).mkdir(parents=True)

    frames_without_face, face_count = [], 0
    with load_detector() as detector:
        for number, frame in frames:
            cv2.imwrite(str(out / "frames" / f"frame_{number:05d}.jpg"), frame)
            faces = detect_faces(detector, frame, use_tiles)
            if not faces:                                # nothing to crop: note it, move on
                frames_without_face.append(number)
                continue
            cv2.imwrite(str(out / "boxes" / f"frame_{number:05d}.jpg"), draw_boxes(frame, faces))
            for i, face in enumerate(faces):
                name = f"frame_{number:05d}_face{i}.png"     # PNG: no extra compression
                cv2.imwrite(str(out / "faces" / name), crop_face(frame, face))
                face_count += 1

    return {"video": video_path.name, "frames": len(frames), "faces": face_count,
            "frames_without_face": frames_without_face, "output": out}


def main():
    parser = argparse.ArgumentParser(description="Extract face crops from videos.")
    parser.add_argument("videos", nargs="+", help="one or more video files")
    parser.add_argument("--every", type=float, default=1.0, help="seconds between frames")
    args = parser.parse_args()
    if len({Path(video).stem for video in args.videos}) < len(args.videos):
        parser.error("two videos have the same name, so their results would overwrite each other")
    for video in args.videos:
        result = run_pipeline(video, args.every)
        print(f"{result['video']}: {result['frames']} frames, {result['faces']} faces, "
              f"{len(result['frames_without_face'])} frames without a face")
        print(f"  saved in {result['output']}")


if __name__ == "__main__":
    main()
