import csv

with open("aggregation_results.csv", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

methods = ["mean", "maximum", "top3"]

for method in methods:

    TP = TN = FP = FN = 0
    inconclusive_real = 0
    inconclusive_fake = 0

    for row in results:

        actual = row["actual"]

        if not row[method]:

            if actual == "Realism":
                inconclusive_real += 1
            else:
                inconclusive_fake += 1

            continue

        score = float(row[method])

        predicted = (
            "Deepfake" if score >= 50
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

    print(f"\n===== {method.upper()} =====")

    print("True Positives:", TP)
    print("True Negatives:", TN)
    print("False Positives:", FP)
    print("False Negatives:", FN)

    print("Inconclusive Real:", inconclusive_real)
    print("Inconclusive Fake:", inconclusive_fake)

    print("\nConfusion Matrix:")
    print("Actual / Predicted   Real   Fake   Inconclusive")
    print(f"Real                 {TN}     {FP}      {inconclusive_real}")
    print(f"Fake                 {FN}     {TP}      {inconclusive_fake}")