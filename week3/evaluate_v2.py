import csv
from classifier_v2 import classify_face_v2
from pathlib import Path
from video_processor import classify_video

dataset_path = Path("dataset")

folders = {
    "videos_real": "Realism",
    "videos_fake": "Deepfake"
}

results = []

fields = [
    "video",
    "actual",
    "predicted",
    "deepfake_score",
    "frames_sampled",
    "frames_analysed",
    "error"
]

with open(
    "evaluation_results_v2.csv",
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(csv_file, fieldnames=fields)

    writer.writeheader()

    for folder, actual_label in folders.items():

        video_files = sorted(
            (dataset_path / folder).glob("*.mp4")
        )

        for video_path in video_files:

            print(f"\nProcessing: {video_path.name}")

            try:

                result = classify_video(
                    str(video_path),
                    10,
                    classifier_fn=classify_face_v2
                )

                row = {
                    "video": video_path.name,
                    "actual": actual_label,
                    "predicted": result["label"],
                    "deepfake_score": result["deepfake_score"],
                    "frames_sampled": result["frames_sampled"],
                    "frames_analysed": result["frames_analysed"],
                    "error": ""
                }

            except Exception as e:

                row = {
                    "video": video_path.name,
                    "actual": actual_label,
                    "predicted": "Error",
                    "deepfake_score": None,
                    "frames_sampled": None,
                    "frames_analysed": None,
                    "error": str(e)
                }

            results.append(row)

            writer.writerow(row)

            csv_file.flush()

            print("Actual:", row["actual"])
            print("Predicted:", row["predicted"])
            print("Deepfake score:", row["deepfake_score"])
            print("Videos processed:", len(results))

correct = sum(
    row["actual"] == row["predicted"]
    for row in results
)

inconclusive = sum(
    row["predicted"] == "Inconclusive"
    for row in results
)

errors = sum(
    row["predicted"] == "Error"
    for row in results
)

total = len(results)

print("\n===== FULL EVALUATION SUMMARY =====")

print("Total videos:", total)
print("Correct predictions:", correct)
print("Inconclusive predictions:", inconclusive)
print("Processing errors:", errors)

if total > 0:
    print(f"Overall accuracy: {correct / total * 100:.2f}%")

print("Results saved to evaluation_results.csv")