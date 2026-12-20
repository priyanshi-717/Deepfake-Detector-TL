import csv

with open("evaluation_results.csv", "r", encoding="utf-8") as file:
    results = list(csv.DictReader(file))

TP = 0
TN = 0
FP = 0
FN = 0

inconclusive_real = 0
inconclusive_fake = 0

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

        if actual == "Realism":
            inconclusive_real += 1
        else:
            inconclusive_fake += 1


precision = TP / (TP + FP) if TP + FP > 0 else 0

recall = TP / (TP + FN) if TP + FN > 0 else 0

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0 else 0
)

print("\n===== CONFUSION MATRIX =====")

print("True Positives:", TP)
print("True Negatives:", TN)
print("False Positives:", FP)
print("False Negatives:", FN)

print("\n===== PERFORMANCE METRICS =====")

print(f"Overall accuracy: {(TP + TN) / len(results) * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1-score: {f1 * 100:.2f}%")

print("\n===== CLASS-WISE PERFORMANCE =====")

print(f"Real videos correctly detected: {TN}/53")
print(f"Fake videos correctly detected: {TP}/53")

print("Inconclusive real videos:", inconclusive_real)
print("Inconclusive fake videos:", inconclusive_fake)