"""Task 5: Face detection and cropping with MediaPipe.

Pipeline: Input (video or image) -> Frame extraction -> Face detection
          -> Face cropping -> Saved face images

Usage:
    python src/extract_faces.py data/sample.mp4        # video, 1 frame/sec
    python src/extract_faces.py data/sample.mp4 0.5   # video, 1 frame every 0.5 sec
    python src/extract_faces.py data/sample.jpg       # single image
"""
import os
import sys

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = "models/blaze_face_short_range.tflite"
FACES_DIR = "outputs/faces"            # cropped faces
BOXED_DIR = "outputs/screenshots"      # frames with bounding boxes drawn
PADDING = 0.2                          # extra margin around the face (20%)

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(BOXED_DIR, exist_ok=True)

if not os.path.exists(MODEL_PATH) or os.path.getsize(MODEL_PATH) == 0:
    raise FileNotFoundError(f"Model file missing or empty: {MODEL_PATH}")

options = vision.FaceDetectorOptions(
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    min_detection_confidence=0.5,
)
detector = vision.FaceDetector.create_from_options(options)


def detect_and_crop(frame_bgr, tag):
    """Detect faces in one BGR frame, draw boxes, save crops.

    Returns the number of faces saved (0 if no face was found).
    """
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # MediaPipe expects RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = detector.detect(mp_image)

    # Handle the "no face detected" case
    if not result.detections:
        print(f"[{tag}] No face detected - skipping")
        return 0

    boxed = frame_bgr.copy()
    saved = 0
    for i, det in enumerate(result.detections):
        box = det.bounding_box
        # Add padding and clamp to image borders
        x1 = max(0, int(box.origin_x - PADDING * box.width))
        y1 = max(0, int(box.origin_y - PADDING * box.height))
        x2 = min(w, int(box.origin_x + box.width * (1 + PADDING)))
        y2 = min(h, int(box.origin_y + box.height * (1 + PADDING)))
        if x2 <= x1 or y2 <= y1:
            continue

        score = det.categories[0].score
        cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(boxed, f"{score:.2f}", (x1, max(15, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        crop = frame_bgr[y1:y2, x1:x2]
        cv2.imwrite(f"{FACES_DIR}/{tag}_face{i}.jpg", crop)
        saved += 1

    cv2.imwrite(f"{BOXED_DIR}/{tag}_boxed.jpg", boxed)
    print(f"[{tag}] {saved} face(s) saved")
    return saved


def process_video(path, every_n_sec=1.0):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * every_n_sec)))
    name = os.path.splitext(os.path.basename(path))[0]

    idx = frames_checked = faces_saved = frames_without_face = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames_checked += 1
            n = detect_and_crop(frame, f"{name}_frame{idx:05d}")
            faces_saved += n
            if n == 0:
                frames_without_face += 1
        idx += 1
    cap.release()

    print("\n--- Summary ---")
    print(f"Frames checked: {frames_checked}")
    print(f"Faces saved: {faces_saved}")
    print(f"Frames with no face: {frames_without_face}")


def process_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    name = os.path.splitext(os.path.basename(path))[0]
    detect_and_crop(img, name)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "data/sample.mp4"
    interval = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    if src.lower().endswith((".jpg", ".jpeg", ".png")):
        process_image(src)
    else:
        process_video(src, interval)
