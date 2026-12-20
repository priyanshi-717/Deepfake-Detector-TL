"""Face detection, cropping and the full video -> faces pipeline.

Usage:
    python src/face_extractor.py [video_path] [min_confidence]
"""

import os
import sys
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision, BaseOptions

from video_utils import extract_frames

MODEL_PATH = "models/blaze_face_short_range.tflite"

def create_detector(model_path=MODEL_PATH, min_confidence=0.5):
    """Build a FaceDetector from the .tflite model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    options = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def detect_faces(detector, img_bgr):
    """Return a list of (x, y, w, h, score) tuples, in pixels."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                        data=np.ascontiguousarray(rgb))
    result = detector.detect(mp_image)

    faces = []
    for det in result.detections:
        bb = det.bounding_box
        faces.append((bb.origin_x, bb.origin_y, bb.width, bb.height,
                      det.categories[0].score))
    return faces


def draw_boxes(img_bgr, faces):
    """Return a copy of the image with a rectangle and score on each face."""
    out = img_bgr.copy()
    for (x, y, w, h, score) in faces:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(out, f"{score:.2f}", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return out


def crop_face(img, x, y, w, h, padding=0.15):
    """Crop a face with extra margin, clamped so it never leaves the image."""
    H, W = img.shape[:2]
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(W, x + w + pad_x)
    y2 = min(H, y + h + pad_y)
    return img[y1:y2, x1:x2]


def clear_dir(path):
    """Create the folder, and delete old .jpg files so results aren't mixed."""
    os.makedirs(path, exist_ok=True)
    for f in os.listdir(path):
        if f.endswith(".jpg"):
            os.remove(os.path.join(path, f))


def process_video(video_path, frames_dir="outputs/frames",
                  faces_dir="outputs/faces", annotated_dir="outputs/annotated",
                  every_n_seconds=1.0, padding=0.15, min_confidence=0.5):
    """Video -> frames -> face detection -> boxes + cropped faces."""
    clear_dir(frames_dir)
    clear_dir(faces_dir)
    clear_dir(annotated_dir)

    frame_paths = extract_frames(video_path, frames_dir, every_n_seconds)
    detector = create_detector(min_confidence=min_confidence)   # create ONCE

    with_face = without_face = faces_saved = 0

    for fp in frame_paths:
        img = cv2.imread(fp)
        name = os.path.splitext(os.path.basename(fp))[0]
        faces = detect_faces(detector, img)

        if not faces:
            print(f"[no face] {name}")
            without_face += 1
            continue

        with_face += 1
        cv2.imwrite(os.path.join(annotated_dir, f"{name}_annotated.jpg"),
                    draw_boxes(img, faces))

        for i, (x, y, w, h, score) in enumerate(faces):
            crop = crop_face(img, x, y, w, h, padding)
            if crop.size == 0:
                continue
            cv2.imwrite(os.path.join(faces_dir, f"{name}_face{i}.jpg"), crop)
            faces_saved += 1

    stats = {"frames": len(frame_paths), "with_face": with_face,
             "without_face": without_face, "faces_saved": faces_saved}
    print("Summary:", stats)
    return stats


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "data/sample_videos/test.mp4"
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5
    process_video(video, min_confidence=conf)