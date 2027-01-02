import os
import glob
import cv2
import matplotlib.pyplot as plt

from face_crop import create_detector, crop_faces
from detector import load_model, predict, fake_probability

TEST_DIR = "data/test_wild"
RESULTS_DIR = "results"
THRESHOLD = 0.5
MODEL_NAMES = [
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "data/models/vit-deepfake-v1"
]


def load_test_faces(test_dir, detector):
    """Crop every face in the test set. Returns (samples, skipped).
    Each sample is (face, true_label, path)."""
    samples = []
    skipped = []
    for true_label in ["real", "fake"]:
        paths = []
        for ext in ["jpg", "jpeg"]:
            paths += glob.glob(f"{test_dir}/{true_label}/*.{ext}")
        for path in sorted(paths):
            img = cv2.imread(path)
            if img is None:
                skipped.append(path)
                continue
            faces = crop_faces(img, detector)
            if not faces:
                skipped.append(path)
                continue
            for face in faces:
                samples.append((face, true_label, path))
    return samples, skipped


def evaluate_model(model_name, samples):
    """Run one model on all samples. Returns counts, uncertain count, mistakes."""
    processor, model = load_model(model_name)
    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    uncertain = 0
    mistakes = []

    for face, true_label, path in samples:
        fake_p = fake_probability(predict(face, processor, model))
        predicted = "fake" if fake_p >= THRESHOLD else "real"

        if 0.4 < fake_p < 0.6:
            uncertain += 1

        if true_label == "fake" and predicted == "fake":
            counts["TP"] += 1
        elif true_label == "real" and predicted == "real":
            counts["TN"] += 1
        elif true_label == "real" and predicted == "fake":
            counts["FP"] += 1
        else:
            counts["FN"] += 1

        if predicted != true_label:
            mistakes.append((path, true_label, fake_p))

    return counts, uncertain, mistakes


def save_confusion_matrix(counts, title, out_path):
    """Draw the 2x2 confusion matrix and save it as an image."""
    matrix = [[counts["TN"], counts["FP"]],
              [counts["FN"], counts["TP"]]]
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(matrix, cmap="Blues")
    for r in range(2):
        for c in range(2):
            ax.text(c, r, matrix[r][c], ha="center", va="center", fontsize=18)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Predicted real", "Predicted fake"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Actually real", "Actually fake"])
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)


def rate(part, whole):
    """Safe percentage: avoids dividing by zero."""
    return part / whole if whole else 0.0


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    detector = create_detector()
    samples, skipped = load_test_faces(TEST_DIR, detector)
    n_real = sum(1 for s in samples if s[1] == "real")
    n_fake = sum(1 for s in samples if s[1] == "fake")
    print(
        f"\nTest faces: {n_real} real, {n_fake} fake. Skipped images: {len(skipped)}")
    for p in skipped:
        print(f"  skipped (no face / unreadable): {p}")

    for name in MODEL_NAMES:
        counts, uncertain, mistakes = evaluate_model(name, samples)
        total = sum(counts.values())

        accuracy = rate(counts["TP"] + counts["TN"], total)
        real_ok = rate(counts["TN"], counts["TN"] + counts["FP"])
        fakes_caught = rate(counts["TP"], counts["TP"] + counts["FN"])

        print(f"\n===== {name} =====")
        print(f"Accuracy:              {accuracy:.1%}")
        print(
            f"Real faces passed:     {real_ok:.1%}  ({counts['TN']}/{counts['TN'] + counts['FP']})")
        print(
            f"Fakes caught:          {fakes_caught:.1%}  ({counts['TP']}/{counts['TP'] + counts['FN']})")
        print(f"In uncertain zone:     {uncertain}/{total}")
        print(f"Counts: {counts}")
        print("Mistakes:")
        for path, true_label, fake_p in mistakes:
            print(f"  {path:<45} truth={true_label:<4}  fake_p={fake_p:.1%}")

        short_name = name.replace("/", "_")
        out_path = f"{RESULTS_DIR}/confusion_{short_name}.png"
        save_confusion_matrix(counts, short_name, out_path)
        print(f"Saved {out_path}")
