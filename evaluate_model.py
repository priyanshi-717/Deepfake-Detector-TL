
import csv
from pathlib import Path

import cv2
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from ivf.face_detection.face_detection import (
    FaceDetector,
    options,
    detect_faces_in_image,
)

from models import deepfake_classifier


# =========================================
# CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "evaluation_dataset"
OUTPUT_CSV = BASE_DIR / "evaluation_results.csv"
DEBUG_DIR = BASE_DIR / "debug_crops"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
LABELS = ["FAKE", "REAL"]


# =========================================
# LOAD DATASET
# =========================================

def load_dataset():

    samples = []

    for folder_name, label in [
        ("fake", "FAKE"),
        ("real", "REAL"),
    ]:

        folder = DATASET_DIR / folder_name

        if not folder.exists():
            print(f"WARNING: Missing folder: {folder}")
            continue

        for image_path in sorted(folder.rglob("*")):

            if (
                image_path.is_file()
                and image_path.suffix.lower() in IMAGE_EXTENSIONS
            ):
                samples.append((image_path, label))

    return samples


# =========================================
# SELECT LARGEST FACE
# =========================================

def select_largest_face(face_results):

    return max(
        face_results,
        key=lambda face: (
            (face["bbox"][2] - face["bbox"][0])
            * (face["bbox"][3] - face["bbox"][1])
        )
    )


# =========================================
# SAVE DEBUG CROP
# =========================================

def save_debug_crop(face_crop, image_path):

    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    output_path = DEBUG_DIR / image_path.name

    success = cv2.imwrite(str(output_path), face_crop)

    if not success:
        print(f"WARNING: Could not save crop: {output_path}")


# =========================================
# MAIN EVALUATION
# =========================================

def main():

    print("\n========== DEEPFAKE MODEL EVALUATION ==========\n")

    samples = load_dataset()

    if not samples:
        print("No images found in evaluation_dataset.")
        return

    print(f"Total images found: {len(samples)}")
    print(f"Model device: {deepfake_classifier.device}")

    results = []

    with FaceDetector.create_from_options(options) as detector:

        for index, (image_path, actual_label) in enumerate(samples, 1):

            print(
                f"\n[{index}/{len(samples)}] "
                f"Processing: {image_path.name}"
            )

            image = cv2.imread(str(image_path))

            if image is None:

                print("ERROR: Could not read image.")

                results.append({
                    "filename": image_path.name,
                    "actual": actual_label,
                    "predicted": "ERROR",
                    "real_score": "",
                    "fake_score": "",
                    "status": "Invalid image",
                })

                continue

            try:

                # Detect faces
                face_results, annotated = detect_faces_in_image(
                    image,
                    detector
                )

                # Handle no-face images
                if not face_results:

                    print("No face detected.")

                    results.append({
                        "filename": image_path.name,
                        "actual": actual_label,
                        "predicted": "NO_FACE",
                        "real_score": "",
                        "fake_score": "",
                        "status": "No face detected",
                    })

                    continue

                # Select largest face
                face = select_largest_face(face_results)
                face_crop = face["crop"]

                # Save extracted crop for inspection
                save_debug_crop(face_crop, image_path)

                # Classify face
                predicted_label, scores = (
                    deepfake_classifier.predict_face(face_crop)
                )

                print(f"Actual:    {actual_label}")
                print(f"Predicted: {predicted_label}")
                print(f"REAL:      {scores['REAL']:.2f}%")
                print(f"FAKE:      {scores['FAKE']:.2f}%")

                results.append({
                    "filename": image_path.name,
                    "actual": actual_label,
                    "predicted": predicted_label,
                    "real_score": scores["REAL"],
                    "fake_score": scores["FAKE"],
                    "status": "Success",
                })

            except Exception as error:

                print(f"ERROR: {error}")

                results.append({
                    "filename": image_path.name,
                    "actual": actual_label,
                    "predicted": "ERROR",
                    "real_score": "",
                    "fake_score": "",
                    "status": str(error),
                })

    # =====================================
    # SAVE CSV
    # =====================================

    fieldnames = [
        "filename",
        "actual",
        "predicted",
        "real_score",
        "fake_score",
        "status",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    # =====================================
    # CALCULATE METRICS
    # =====================================

    successful = [
        row for row in results
        if row["status"] == "Success"
    ]

    print("\n========== EVALUATION SUMMARY ==========")

    print(f"Total images:        {len(results)}")
    print(f"Successfully tested: {len(successful)}")
    print(f"Unsuccessful:        {len(results) - len(successful)}")

    if not successful:

        print("No images could be evaluated.")
        return

    y_true = [row["actual"] for row in successful]
    y_pred = [row["predicted"] for row in successful]

    accuracy = accuracy_score(y_true, y_pred)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=LABELS,
            zero_division=0
        )
    )

    print("Confusion Matrix (FAKE, REAL):")

    print(
        confusion_matrix(
            y_true,
            y_pred,
            labels=LABELS
        )
    )

    print("\nCSV saved at:")
    print(OUTPUT_CSV)

    print("\nDebug crops saved at:")
    print(DEBUG_DIR)

    print("\n========== EVALUATION COMPLETE ==========")


if __name__ == "__main__":
    main()
