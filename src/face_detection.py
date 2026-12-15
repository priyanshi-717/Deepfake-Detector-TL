import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


def create_detector(model_path, confidence=0.5):
    """Initialize the MediaPipe face detector."""

    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(
            model_asset_path=model_path
        ),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=confidence
    )

    return vision.FaceDetector.create_from_options(options)


def extract_faces(frame, detector):
    """Detect and crop faces from a BGR image."""

    H, W = frame.shape[:2]

    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    cropped_faces = []

    for detection in result.detections:

        box = detection.bounding_box

        x = box.origin_x
        y = box.origin_y
        w = box.width
        h = box.height

        x1 = max(0, x)
        y1 = max(0, y)

        x2 = min(W, x + w)
        y2 = min(H, y + h)

        if x2 <= x1 or y2 <= y1:
            continue

        face = frame[y1:y2, x1:x2].copy()

        cropped_faces.append(face)

    return cropped_faces
