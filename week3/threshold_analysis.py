import csv

with open("evaluation_results.csv", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

thresholds = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]

print("Threshold | Accuracy | Precision | Recall | F1-score")
print("-" * 60)

for threshold in thresholds:

    TP = TN = FP = FN = 0
    missed_fake = 0

    for row in results:

        actual = row["actual"]

        if not row["deepfake_score"]:

            if actual == "Deepfake":
                missed_fake += 1

            continue

        score = float(row["deepfake_score"])

        predicted = (
            "Deepfake" if score >= threshold
            else "Realism"
        )

        if actual == "Deepfake" and predicted == "Deepfake":
            TP += 1

        elif actual == "Realism" and predicted == "Realism":
            TN += 1

        elif actual == "Realism" and predicted == "Deepfake":
            FP += 1

        else:
            FN += 1

    accuracy = (TP + TN) / len(results)

    precision = TP / (TP + FP) if TP + FP else 0

    recall = TP / (TP + FN + missed_fake) if TP + FN + missed_fake else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"{threshold:>8}% | "
        f"{accuracy:>8.2%} | "
        f"{precision:>9.2%} | "
        f"{recall:>6.2%} | "
        f"{f1:>8.2%}"
    )