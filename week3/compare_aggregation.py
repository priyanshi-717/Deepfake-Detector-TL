import csv
import numpy as np

from pathlib import Path
from video_processor import classify_video

methods = ["mean", "maximum", "top3"]

results = []

folders = {
    "videos_real": "Realism",
    "videos_fake": "Deepfake"
}

for folder, actual in folders.items():

    videos = sorted(
        (Path("dataset") / folder).glob("*.mp4")
    )

    for video in videos:

        print(f"Processing: {video.name}")

        result = classify_video(str(video), 10)

        scores = [
            frame["deepfake_score"]
            for frame in result["frame_results"]
        ]

        row = {
            "video": video.name,
            "actual": actual
        }

        if not scores:

            for method in methods:
                row[method] = None

        else:

            row["mean"] = float(np.mean(scores))

            row["maximum"] = float(np.max(scores))

            row["top3"] = float(
                np.mean(sorted(scores, reverse=True)[:3])
            )

        results.append(row)


with open(
    "aggregation_results.csv",
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=["video", "actual"] + methods
    )

    writer.writeheader()
    writer.writerows(results)


print("\n===== AGGREGATION COMPARISON =====")

print("Method   | Accuracy | Precision | Recall | F1-score")

for method in methods:

    TP = TN = FP = FN = 0

    total_fake = sum(
        row["actual"] == "Deepfake"
        for row in results
    )

    for row in results:

        score = row[method]

        if score is None:
            continue

        predicted = (
            "Deepfake" if score >= 50
            else "Realism"
        )

        actual = row["actual"]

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

    recall = TP / total_fake if total_fake else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    print(
        f"{method:<8} | "
        f"{accuracy:>8.2%} | "
        f"{precision:>9.2%} | "
        f"{recall:>6.2%} | "
        f"{f1:>8.2%}"
    )
    