import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "data" / "extracted_frames"
OUTPUT_DIR = BASE_DIR / "data" / "detected_faces"
MODEL_PATH = BASE_DIR / "models" / "face_detection_yunet.onnx"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

detector = cv2.FaceDetectorYN.create(
    str(MODEL_PATH),
    "",
    (320, 320),
    0.8,
    0.3,
    5000
)

processed_count = 0
total_faces = 0

for video_folder in sorted(INPUT_DIR.iterdir()):

    if not video_folder.is_dir():
        continue

    video_output_dir = OUTPUT_DIR / video_folder.name
    video_output_dir.mkdir(parents=True, exist_ok=True)

    for image_path in sorted(video_folder.glob("*.jpg")):

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]
        detector.setInputSize((width, height))

        _, faces = detector.detect(image)

        if faces is not None:
            for face in faces:
                x, y, w, h = face[:4].astype(int)

                cv2.rectangle(
                    image,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                total_faces += 1

        else:
            print(f"No face detected: {image_path.name}")

        output_path = video_output_dir / image_path.name
        cv2.imwrite(str(output_path), image)

        processed_count += 1

print("\nFace detection complete!")
print("Frames processed:", processed_count)
print("Total faces detected:", total_faces)
print("Output folder:", OUTPUT_DIR)


