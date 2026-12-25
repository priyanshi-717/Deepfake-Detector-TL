
import os
import cv2

# Reuse Week 1 face detection code
from ivf.face_detection.face_detection import (
    FaceDetector,
    options,
    detect_faces_in_image
)

# Import Week 2 fine-tuned classifier
from models.deepfake_classifier import predict_face


# Input image
IMAGE_PATH = os.path.join(
    "test_images",
    "test.jpg"
)

# Output folders
OUTPUT_DIR = "test_results"
FACES_DIR = os.path.join(OUTPUT_DIR, "detected_faces")

os.makedirs(FACES_DIR, exist_ok=True)


def main():

    print("\n========== FULL DEEPFAKE DETECTION PIPELINE ==========")

    # 1. Load image
    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(
            f"Cannot load image: {IMAGE_PATH}"
        )

    print("\nImage loaded successfully!")
    print("Image dimensions:", image.shape)

    # 2. Detect faces using Week 1 code
    with FaceDetector.create_from_options(options) as detector:

        face_results, annotated = detect_faces_in_image(
            image,
            detector
        )

    # 3. Handle no faces
    if not face_results:
        print("\nNo faces detected in the image.")
        return

    print("\n========== CLASSIFICATION RESULTS ==========")

    # 4. Classify every detected face
    for face in face_results:

        face_number = face["face_number"]
        face_crop = face["crop"]

        print(f"\n--- FACE {face_number} ---")

        # Save face crop
        crop_path = os.path.join(
            FACES_DIR,
            f"face_{face_number}.jpg"
        )

        cv2.imwrite(crop_path, face_crop)

        print("Face crop saved:", crop_path)

        # Classify using fine-tuned model
        predicted_label, scores = predict_face(face_crop)

        print("Prediction:", predicted_label)

        print("FAKE score:", scores.get("FAKE", 0), "%")
        print("REAL score:", scores.get("REAL", 0), "%")

        print(
            "Face detection score:",
            round(face["detection_confidence"] * 100, 2),
            "%"
        )

        # Add prediction to annotated image
        x1, y1, x2, y2 = face["bbox"]

        color = (
            (0, 0, 255)
            if predicted_label == "FAKE"
            else (0, 255, 0)
        )

        cv2.putText(
            annotated,
            f"Face {face_number}: {predicted_label}",
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    # 5. Save annotated image
    annotated_path = os.path.join(
        OUTPUT_DIR,
        "annotated_result.jpg"
    )

    cv2.imwrite(annotated_path, annotated)

    print("\nAnnotated image saved:", annotated_path)

    print("\n========== PIPELINE COMPLETED ==========")


if __name__ == "__main__":
    main()

