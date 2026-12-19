import cv2
import mediapipe as mp
import os

os.makedirs("outputs/faces", exist_ok=True)

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceDetectorOptions(
    base_options=BaseOptions(
        model_asset_path="models/blaze_face_short_range.tflite"
    ),
    running_mode=RunningMode.IMAGE,
    min_detection_confidence=0.3
)

# Read image
img = cv2.imread("samples/images/test.jpg")

if img is None:
    print("Image not found!")
    exit()

height, width = img.shape[:2]

rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

mp_img = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_img
)

# Detect and crop
with FaceDetector.create_from_options(options) as detector:

    results = detector.detect(mp_img)

    if results.detections:

        print("Faces detected:", len(results.detections))

        for i, detection in enumerate(results.detections):

            bbox = detection.bounding_box

            x = bbox.origin_x
            y = bbox.origin_y
            w = bbox.width
            h = bbox.height

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            face = img[y1:y2, x1:x2]

            if face.size == 0:
                continue

            filename = f"outputs/faces/face_{i+1}.jpg"

            cv2.imwrite(filename, face)

            print("Saved:", filename)

    else:
        print("No faces detected!")