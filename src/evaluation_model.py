
from pathlib import Path
from community_forensics_model import predict_image


base_dir = Path("data/sample/image")

real_dir = base_dir / "real"
fake_dir = base_dir / "fake"


# Confusion matrix counters
correct = 0
total = 0

true_real = 0
false_real = 0

true_fake = 0
false_fake = 0


def evaluate_folder(folder, actual_label):

    global correct, total
    global true_real, false_real
    global true_fake, false_fake

    image_extensions = {".jpg", ".jpeg", ".png", ".webp"}

    images = [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in image_extensions
    ]

    print(f"\nTesting {actual_label} images: {len(images)}")

    for image_path in images:

        try:
            prediction, real_score, fake_score = predict_image(str(image_path))

            total += 1

            if prediction == actual_label:
                correct += 1

            if actual_label == "Real":

                if prediction == "Real":
                    true_real += 1
                else:
                    false_fake += 1

            else:

                if prediction == "Fake":
                    true_fake += 1
                else:
                    false_real += 1

            print(
                f"{image_path.name}: {prediction} "
                f"(Real: {real_score * 100:.2f}%, "
                f"Fake: {fake_score * 100:.2f}%)"
            )

        except Exception as e:
            print(f"Error processing {image_path.name}: {e}")


# Run evaluation
evaluate_folder(real_dir, "Real")
evaluate_folder(fake_dir, "Fake")


# Calculate metrics
accuracy = correct / total * 100 if total else 0

fake_precision = (
    true_fake / (true_fake + false_real) * 100
    if true_fake + false_real else 0
)

fake_recall = (
    true_fake / (true_fake + false_fake) * 100
    if true_fake + false_fake else 0
)

real_precision = (
    true_real / (true_real + false_fake) * 100
    if true_real + false_fake else 0
)

real_recall = (
    true_real / (true_real + false_real) * 100
    if true_real + false_real else 0
)


# Display results
print("\n========== EVALUATION RESULTS ==========")

print("Total images tested:", total)
print("Correct predictions:", correct)
print(f"Accuracy: {accuracy:.2f}%")

print("\nConfusion Matrix")
print("                 Predicted Real   Predicted Fake")
print(f"Actual Real          {true_real:<15} {false_fake}")
print(f"Actual Fake          {false_real:<15} {true_fake}")

print("\nFake Class Metrics")
print(f"Precision: {fake_precision:.2f}%")
print(f"Recall:    {fake_recall:.2f}%")

print("\nReal Class Metrics")
print(f"Precision: {real_precision:.2f}%")
print(f"Recall:    {real_recall:.2f}%")
