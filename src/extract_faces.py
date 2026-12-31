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
    """download Blazeface model if not present."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print("Downloading mediapipe model")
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


def crop_faces_from_frame(frame, detector, padding: float = 0.2):
    """detects and returns a list of cropped face images from a single frame"""
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    crops = []
    for detection in result.detections:
        bbox = detection.bounding_box
        pad_x = int(bbox.width * padding)
        pad_y = int(bbox.height * padding)

        x1 = max(0, bbox.origin_x - pad_x)
        y1 = max(0, bbox.origin_y - pad_y)
        x2 = min(w, bbox.origin_x + bbox.width + pad_x)
        y2 = min(h, bbox.origin_y + bbox.height + pad_y)

        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            crops.append(crop)
    return crops


def extract_from_image(image_path: str, output_dir: str = "output"):
    os.makedirs(output_dir, exist_ok=True)
    frame = cv2.imread(image_path)
    if frame is None:
        raise FileNotFoundError(f"couldnt read image: {image_path}")

    with create_detector() as detector:
        faces = crop_faces_from_frame(frame, detector)

    for idx, face in enumerate(faces):
        out_path = os.path.join(output_dir, f"image_face_{idx}.jpg")
        cv2.imwrite(out_path, face)

    print(f"Extracted {len(faces)} faces from {image_path} -> {output_dir}/")


def extract_from_video(video_path: str, output_dir: str = "output", frame_step: int = 15):
    """sample a specific steps of frame at a time from a video and save detected faces"""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    frame_idx = 0
    saved_count = 0

    with create_detector() as detector:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                faces = crop_faces_from_frame(frame, detector)
                for face_idx, face in enumerate(faces):
                    out_path = os.path.join(
                        output_dir, f"frame_{frame_idx}_face_{face_idx}.jpg"
                    )
                    cv2.imwrite(out_path, face)
                    saved_count += 1

            frame_idx += 1

    cap.release()
    print(f"Processed {frame_idx} frames. Saved {saved_count} faces at {output_dir}/")


if __name__ == "__main__":
    # putting a sample image or video in samples then running for testing.
    sample_video = os.path.join("samples", "test.mp4")
    sample_image = os.path.join("samples", "test.jpg")
    if os.path.exists(sample_video):
        extract_from_video(sample_video)
    elif os.path.exists(sample_image):
        extract_from_image(sample_image)
    else:
        print("Place a 'test.jpg' or 'test.mp4' inside the samples/ folder and re-run.")