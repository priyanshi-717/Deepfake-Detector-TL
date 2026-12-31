import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent

image_path = base_dir / "sample_inputs" / "sample.jpg"
model_path = base_dir / "models" / "blaze_face_short_range.tflite"

# Load image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")
height, width = image.shape[:2]

keypoint_names = [
    "Right eye",
    "Left eye",
    "Nose tip",
    "Mouth center",
    "Right ear",
    "Left ear"
]
# height, width = image.shape[:2]

# image = image[
#     int(height * 0.30):int(height * 0.60),
#     int(width * 0.20):int(width * 0.72)
# ].copy()

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Configure the face detector
base_options = python.BaseOptions(
    model_asset_path=str(model_path)
)

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.3
)

# Create a MediaPipe image
mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

# Perform face detection
with vision.FaceDetector.create_from_options(options) as detector:
    result = detector.detect(mp_image)

print("Number of faces detected:", len(result.detections))
if not result.detections:
    print("No faces detected.")

    cv2.putText(
        image,
        "No faces detected",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

# Draw bounding boxes
for i, detection in enumerate(result.detections):

    bbox = detection.bounding_box

    x = bbox.origin_x
    y = bbox.origin_y
    w = bbox.width
    h = bbox.height

    confidence = detection.categories[0].score
        # Draw facial keypoints
    for j, keypoint in enumerate(detection.keypoints):

        kx = int(keypoint.x * width)
        ky = int(keypoint.y * height)

        name = keypoint_names[j]

        print(f"{name}: ({kx}, {ky})")

        cv2.circle(
            image,
            (kx, ky),
            4,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            image,
            str(j),
            (kx + 5, ky - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 0, 255),
            1
        )
    print(f"\nFace {i + 1}")
    print("Bounding box:", (x, y, w, h))
    print("Confidence:", confidence)

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        f"Face: {confidence:.2f}",
        (x, max(20, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2
    )

cv2.namedWindow("Face Detection", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Face Detection", 1000, 700)

show_image("Face Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
