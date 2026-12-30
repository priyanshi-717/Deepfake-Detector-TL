"""Reproduce the Week 3 comparison without downloading the video dataset."""
from collections import Counter
import csv
from pathlib import Path

with Path(__file__).with_name("aggregation_results.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))

for method in ("maximum", "top3", "mean"):
    counts = Counter()
    for row in rows:
        score = row[method]
        prediction = "Inconclusive"
        if score:
            prediction = "Deepfake" if float(score) >= 50 else "Realism"
        counts[row["actual"], prediction] += 1
    correct = sum(n for (actual, predicted), n in counts.items() if actual == predicted)
    print(f"{method}  {correct}/{len(rows)}  {correct / len(rows):.2%}")
    if method == "maximum":
        print("Actual / predicted     Real    Fake    Inconclusive")
        for label in ("Realism", "Deepfake"):
            print(f"{label:18}", *(f"{counts[label, p]:7}" for p in
                                   ("Realism", "Deepfake", "Inconclusive")))
