import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image


import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path


def crop_face(image, bbox):

    height, width = image.shape[:2]

    # Original bounding box
    x = bbox.origin_x
    y = bbox.origin_y
    w = bbox.width
    h = bbox.height

    # Clip bounding box
    x1 = max(0, x)
    y1 = max(0, y)

    x2 = min(width, x + w)
    y2 = min(height, y + h)

    # Validate bounding box
    if x2 <= x1 or y2 <= y1:
        return None

    # Extract face
    face = image[y1:y2, x1:x2].copy()

    return face


base_dir = Path(__file__).resolve().parent.parent

image_path = base_dir / "sample_inputs" / "sample.jpg"

model_path = (
    base_dir / "models" /
    "blaze_face_short_range.tflite"
)

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load image.")

rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

options = vision.FaceDetectorOptions(
    base_options=python.BaseOptions(
        model_asset_path=str(model_path)
    ),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.3
)

mp_image = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_image
)

with vision.FaceDetector.create_from_options(options) as detector:
    result = detector.detect(mp_image)

print("Original image shape:", image.shape)
print("Faces detected:", len(result.detections))

for i, detection in enumerate(result.detections):

    face = crop_face(image, detection.bounding_box)

    if face is None:
        print(f"Face {i + 1}: Invalid crop")
        continue

    print(f"Face {i + 1} shape:", face.shape)

    # Resize only for display
    h, w = face.shape[:2]

    scale = min(1200 / w, 700 / h, 1.0)

    display_face = cv2.resize(
        face,
        (
            max(1, int(w * scale)),
            max(1, int(h * scale))
        ),
        interpolation=cv2.INTER_AREA
    )

    show_image(f"Face {i + 1}", display_face)

if not result.detections:
    print("No faces detected.")

cv2.waitKey(0)
cv2.destroyAllWindows()
