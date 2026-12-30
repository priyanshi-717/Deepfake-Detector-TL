
import cv2
import mediapipe as mp
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent / "blaze_face_short_range.tflite"


def create_detector(model_path=MODEL_PATH, confidence=0.5):

    weights = Path(model_path).read_bytes()
    if weights[4:8] != b"TFL3":
        raise ValueError("Invalid BlazeFace model. Check the uploaded .tflite file.")

    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(
            model_asset_buffer=weights
        ),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=confidence
    )

    return vision.FaceDetector.create_from_options(options)


def extract_faces(frame, detector):

    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    H, W = frame.shape[:2]

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    cropped_faces = []

    for detection in result.detections:

        box = detection.bounding_box

        x1 = max(0, box.origin_x)
        y1 = max(0, box.origin_y)

        x2 = min(W, box.origin_x + box.width)
        y2 = min(H, box.origin_y + box.height)

        if x2 > x1 and y2 > y1:

            face = frame[y1:y2, x1:x2].copy()

            cropped_faces.append(face)

    return cropped_faces
