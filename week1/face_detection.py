"""Detect faces in images using OpenCV's Haar Cascade and save face crops.

This is a lightweight baseline detector for learning and preprocessing. It is
not a deepfake classifier and does not determine whether a face is genuine.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def detect_and_crop(image_path: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"Skipping unreadable image: {image_path}")
        return 0

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade: {cascade_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
    )

    annotated = image.copy()
    if len(faces) == 0:
        print(f"No face detected in {image_path.name}")
    else:
        for index, (x, y, width, height) in enumerate(faces, start=1):
            # Clamp coordinates to image bounds before cropping.
            x1, y1 = max(0, x), max(0, y)
            x2 = min(image.shape[1], x + width)
            y2 = min(image.shape[0], y + height)
            face_crop = image[y1:y2, x1:x2]
            if face_crop.size:
                crop_path = output_dir / f"{image_path.stem}_face_{index}.jpg"
                cv2.imwrite(str(crop_path), face_crop)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

    annotated_path = output_dir / f"{image_path.stem}_detected.jpg"
    cv2.imwrite(str(annotated_path), annotated)
    print(f"{image_path.name}: {len(faces)} face(s); annotated image: {annotated_path}")
    return len(faces)


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and crop faces from images.")
    parser.add_argument("--input", required=True, type=Path,
                        help="An image file or a directory containing images.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/faces"))
    args = parser.parse_args()

    if args.input.is_file():
        detect_and_crop(args.input, args.output_dir)
    elif args.input.is_dir():
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in image_extensions)
        if not files:
            print(f"No supported images found in {args.input}")
        for image_path in files:
            detect_and_crop(image_path, args.output_dir)
    else:
        raise FileNotFoundError(f"Input path does not exist: {args.input}")


if __name__ == "__main__":
    main()
