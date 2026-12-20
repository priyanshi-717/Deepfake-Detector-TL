
import cv2
import mediapipe as mp
from pathlib import Path


def detect_and_crop_faces(image_path, output_dir):

    # 1. Read image
    image = cv2.imread(str(image_path))

    if image is None:
        print("Error: Image not found!")
        return []

    height, width, _ = image.shape

    # 2. Initialize face detector
    mp_face_detection = mp.solutions.face_detection

    face_detector = mp_face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5
    )

    # 3. Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 4. Detect faces
    results = face_detector.process(rgb_image)

    # 5. Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cropped_faces = []

    # 6. Process detected faces
    if results.detections:

        for i, detection in enumerate(results.detections):

            bbox = detection.location_data.relative_bounding_box

            x = int(bbox.xmin * width)
            y = int(bbox.ymin * height)
            w = int(bbox.width * width)
            h = int(bbox.height * height)

            # Clip coordinates to image boundaries
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            # Skip invalid crops
            if x2 <= x1 or y2 <= y1:
                continue

            # Draw bounding box
            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # Crop face from original image
            face = image[y1:y2, x1:x2].copy()

            cropped_faces.append(face)

            # Save cropped face
            cv2.imwrite(
                str(output_dir / f"face_{i + 1}.jpg"),
                face
            )

            print(f"Face {i + 1} detected and saved!")

        cv2.imwrite(
            str(output_dir / "detected_faces.jpg"),
            image
        )

    else:
        print("No faces detected!")

    # 7. Release detector resources
    face_detector.close()

    return cropped_faces


# Run the function
if __name__ == "__main__":

    faces = detect_and_crop_faces(
        "data/sample/image/mult_faces.jpg",
        "data/processed/image"
    )

    print("Total faces detected:", len(faces))
