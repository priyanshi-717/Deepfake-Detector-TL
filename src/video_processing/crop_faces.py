import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "data" / "extracted_frames"
OUTPUT_DIR = BASE_DIR / "data" / "cropped_faces"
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

        if faces is None:
            continue

        for index, face in enumerate(faces):

            x, y, w, h = face[:4].astype(int)

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(width, x + w)
            y2 = min(height, y + h)

            cropped_face = image[y1:y2, x1:x2]

            if cropped_face.size == 0:
                continue

            output_path = (
                video_output_dir /
                f"{image_path.stem}_face_{index + 1}.jpg"
            )

            cv2.imwrite(str(output_path), cropped_face)
            total_faces += 1

print("\nFace cropping complete!")
print("Total faces saved:", total_faces)
print("Output folder:", OUTPUT_DIR)