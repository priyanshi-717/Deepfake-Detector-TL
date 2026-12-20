import csv


def calculate_metrics(file_path):

    with open(file_path, encoding="utf-8") as file:
        results = list(csv.DictReader(file))

    TP = TN = FP = FN = 0
    inconclusive = 0

    total_fake = sum(
        row["actual"] == "Deepfake"
        for row in results
    )

    for row in results:

        actual = row["actual"]
        predicted = row["predicted"]

        if actual == "Deepfake" and predicted == "Deepfake":
            TP += 1

        elif actual == "Realism" and predicted == "Realism":
            TN += 1

        elif actual == "Realism" and predicted == "Deepfake":
            FP += 1

        elif actual == "Deepfake" and predicted == "Realism":
            FN += 1

        elif predicted == "Inconclusive":
            inconclusive += 1

    accuracy = (TP + TN) / len(results)

    precision = TP / (TP + FP) if TP + FP else 0

    recall = TP / total_fake if total_fake else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    coverage = (TP + TN + FP + FN) / len(results)

    return {
        "True Positives": TP,
        "True Negatives": TN,
        "False Positives": FP,
        "False Negatives": FN,
        "Inconclusive": inconclusive,
        "Accuracy": f"{accuracy:.2%}",
        "Precision": f"{precision:.2%}",
        "Recall": f"{recall:.2%}",
        "F1-score": f"{f1:.2%}",
        "Coverage": f"{coverage:.2%}"
    }


model1 = calculate_metrics("evaluation_results.csv")

model2 = calculate_metrics("evaluation_results_v2.csv")

print("\n========== MODEL COMPARISON ==========\n")

print(f"{'Metric':<22} {'Model 1':>12} {'Model 2':>12}")

print("-" * 48)

for metric in model1:

    print(
        f"{metric:<22} "
        f"{str(model1[metric]):>12} "
        f"{str(model2[metric]):>12}"
    )