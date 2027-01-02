import cv2
import mediapipe as mp

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode

# Configure detector
options = FaceDetectorOptions(
    base_options=BaseOptions(
        model_asset_path="models/blaze_face_short_range.tflite"
    ),
    running_mode=RunningMode.IMAGE,
    min_detection_confidence=0.3
)

# Load image
img = cv2.imread("samples/images/test.jpg")

if img is None:
    print("Image not found!")
    exit()

height, width = img.shape[:2]

# Convert BGR to RGB
rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert to MediaPipe image
mp_img = mp.Image(
    image_format=mp.ImageFormat.SRGB,
    data=rgb_img
)

# Detect faces
with FaceDetector.create_from_options(options) as detector:

    results = detector.detect(mp_img)

    print("Faces detected:", len(results.detections))

    for detection in results.detections:

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        # Draw rectangle
        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        confidence = detection.categories[0].score

        cv2.putText(
            img,
            f"{confidence:.2f}",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

# Display result
cv2.imshow("Face Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()