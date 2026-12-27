
import cv2

from ivf.face_detection.face_detection import (
    FaceDetector,
    options,
    detect_faces_in_image
)

print("Starting face detection test...")

image_path = "test.jpg"

image = cv2.imread(image_path)

if image is None:
    raise ValueError("Could not read test.jpg. Check its location.")

print("Image loaded successfully:", image.shape)

with FaceDetector.create_from_options(options) as detector:

    face_results, annotated = detect_faces_in_image(
        image,
        detector
    )

print("\n========== TEST RESULTS ==========")
print("Total faces:", len(face_results))

for face in face_results:

    print(
        f"Face {face['face_number']}: "
        f"Detection confidence = "
        f"{face['detection_confidence']:.3f}"
    )

    cv2.imwrite(
        f"test_face_{face['face_number']}.jpg",
        face["crop"]
    )

cv2.imwrite("test_annotated.jpg", annotated)

print("\nTest completed!")
