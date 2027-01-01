import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
MODEL_PATH = os.path.join("models", "blaze_face_short_range.tflite")


def ensure_model():
    """Download the BlazeFace TFLite model if it is not already present."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe BlazeFace model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print(f"Saved model to {MODEL_PATH}")


def create_detector(min_confidence: float = 0.5):
    ensure_model()
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def detect_and_crop_faces(frame, detector, padding: float = 0.2):
    """Detect faces, draw bounding boxes on a copy of the frame, and return (annotated_frame, crops)."""
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    annotated = frame.copy()
    crops = []

    for detection in result.detections:
        bbox = detection.bounding_box
        score = detection.categories[0].score if detection.categories else 0.0

        # Draw tight detection bounding box + confidence score on annotated copy
        bx1, by1 = max(0, bbox.origin_x), max(0, bbox.origin_y)
        bx2, by2 = min(w, bbox.origin_x + bbox.width), min(h, bbox.origin_y + bbox.height)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"Face {score:.2f}",
            (bx1, max(20, by1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )

        # Apply padding for cleaner face crops
        pad_x = int(bbox.width * padding)
        pad_y = int(bbox.height * padding)
        x1 = max(0, bbox.origin_x - pad_x)
        y1 = max(0, bbox.origin_y - pad_y)
        x2 = min(w, bbox.origin_x + bbox.width + pad_x)
        y2 = min(h, bbox.origin_y + bbox.height + pad_y)

        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(crop)

    return annotated, crops


def crop_faces_from_frame(frame, detector, padding: float = 0.2):
    """Backward-compatible helper used by app.py that returns only cropped BGR face images."""
    _, crops = detect_and_crop_faces(frame, detector, padding=padding)
    return crops


def extract_from_image(image_path: str, output_dir: str = "output"):
    annotated_dir = os.path.join(output_dir, "annotated")
    faces_dir = os.path.join(output_dir, "faces")
    os.makedirs(annotated_dir, exist_ok=True)
    os.makedirs(faces_dir, exist_ok=True)

    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    with create_detector() as detector:
        annotated, faces = detect_and_crop_faces(frame, detector)

    if not faces:
        print(f"No faces detected in {image_path}.")
        return

    cv2.imwrite(os.path.join(annotated_dir, "image_annotated.jpg"), annotated)
    for idx, face in enumerate(faces):
        cv2.imwrite(os.path.join(faces_dir, f"image_face_{idx}.jpg"), face)

    print(f"Detected {len(faces)} face(s) in {image_path}. Saved annotated frame and crops to {output_dir}/")


def extract_from_video(
    video_path: str,
    output_dir: str = "output",
    interval_seconds: float = 1.0,
    frame_step: int | None = None,
):
    """Extract raw frames (1/sec by default or fixed step), draw bounding boxes, and save face crops."""
    frames_dir = os.path.join(output_dir, "frames")
    annotated_dir = os.path.join(output_dir, "annotated")
    faces_dir = os.path.join(output_dir, "faces")
    for folder in (frames_dir, annotated_dir, faces_dir):
        os.makedirs(folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = frame_step if frame_step is not None else max(1, int(round(fps * interval_seconds)))

    frame_idx = 0
    extracted_frames = 0
    saved_faces = 0
    no_face_frames = 0

    with create_detector() as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                extracted_frames += 1
                cv2.imwrite(os.path.join(frames_dir, f"frame_{frame_idx}.jpg"), frame)

                annotated, faces = detect_and_crop_faces(frame, detector)
                if not faces:
                    no_face_frames += 1
                else:
                    cv2.imwrite(os.path.join(annotated_dir, f"frame_{frame_idx}_boxed.jpg"), annotated)
                    for face_idx, face in enumerate(faces):
                        cv2.imwrite(
                            os.path.join(faces_dir, f"frame_{frame_idx}_face_{face_idx}.jpg"),
                            face,
                        )
                        saved_faces += 1

            frame_idx += 1

    cap.release()
    print(
        f"Processed {frame_idx} total frames (~{fps:.1f} FPS, step={step}). "
        f"Saved {extracted_frames} raw frame(s), {saved_faces} face crop(s). "
        f"Frames with no face detected: {no_face_frames}."
    )


if __name__ == "__main__":
    sample_video = os.path.join("samples", "test.mp4")
    sample_image = os.path.join("samples", "test.jpg")

    if os.path.exists(sample_video):
        extract_from_video(sample_video, interval_seconds=1.0)
    elif os.path.exists(sample_image):
        extract_from_image(sample_image)
    else:
        print("Place a 'test.jpg' or 'test.mp4' inside the samples/ folder and re-run.")