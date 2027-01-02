import matplotlib.pyplot as plt
import random
import subprocess
import csv
import sys
from pathlib import Path
import cv2

# -----------------------------------
# Configuration
# -----------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "week2"))

from detector import (
    load_classifier,
    analyze_video,
    create_detector,
    FACE_MODEL_PATH
)

import pandas as pd
import numpy as np
import torch
import time
import gc

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

BENCHMARK_DIR = ROOT_DIR / "week3" / "data" / "benchmark"

TEST_LIST = BENCHMARK_DIR / "List_of_testing_videos.txt"

DATASET_ID = "reubensuju/celeb-df-v2"

SEED = 42
VIDEOS_PER_CLASS = 20
RESULTS_DIR = (
    ROOT_DIR / "week3" / "results" / "video_benchmark"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = [
    "resnet18",
    "efficientnet_b0",
    "vit"
]

NUM_FRAMES = 24
PADDING = 0.2
THRESHOLD = 0.5

# -----------------------------------
# Select benchmark videos
# -----------------------------------

def select_videos():

    real_videos = []
    fake_videos = []

    with open(TEST_LIST, "r", encoding="utf-8") as file:

        for line in file:

            if not line.strip():
                continue

            label, video_path = line.strip().split(
                maxsplit=1
            )

            folder = video_path.split("/")[0]

            if label == "1" and folder in [
                "Celeb-real",
                "YouTube-real"
            ]:
                real_videos.append(video_path)

            elif label == "0" and folder == "Celeb-synthesis":
                fake_videos.append(video_path)

            else:
                raise ValueError(
                    f"Unexpected entry: {line}"
                )

    print("Available real videos:", len(real_videos))
    print("Available fake videos:", len(fake_videos))

    rng = random.Random(SEED)

    selected_real = rng.sample(
        real_videos, VIDEOS_PER_CLASS
    )

    selected_fake = rng.sample(
        fake_videos, VIDEOS_PER_CLASS
    )

    selected = [
        ("real", path) for path in selected_real
    ] + [
        ("fake", path) for path in selected_fake
    ]

    manifest_path = BENCHMARK_DIR / "selected_videos.csv"

    with open(
        manifest_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "label",
            "source_path"
        ])

        writer.writerows(selected)

    print("\nSelected real videos:", len(selected_real))
    print("Selected fake videos:", len(selected_fake))
    print("Manifest saved:", manifest_path)

    return selected


# -----------------------------------
# Download selected videos
# -----------------------------------

def download_videos(selected):

    failed = []

    for index, (label, source_path) in enumerate(
        selected, start=1
    ):

        target_dir = BENCHMARK_DIR / label

        target_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        filename = Path(source_path).name

        target_path = target_dir / filename

        print(
            f"\n[{index}/{len(selected)}] "
            f"{source_path}"
        )

        if target_path.exists() and target_path.stat().st_size > 0:

            print("Already downloaded.")
            continue

        command = [
            sys.executable,
            "-m", "kaggle",
            "datasets", "download",
            "-d", DATASET_ID,
            "-f", source_path,
            "-p", str(target_dir),
            "--unzip"
        ]

        try:

            subprocess.run(
                command,
                check=True
            )

            # Handle preserved dataset subfolders
            nested_path = target_dir / source_path

            if nested_path.exists():
                nested_path.replace(target_path)

            if not target_path.exists() or target_path.stat().st_size == 0:
                raise FileNotFoundError(target_path)

            print("Download successful.")

        except (subprocess.CalledProcessError, OSError) as error:

            print("Download failed:", error)

            failed.append(source_path)

    print("\n----- DOWNLOAD SUMMARY -----")

    print("Requested:", len(selected))
    print("Failed:", len(failed))

    for path in failed:
        print(path)

def evaluate_benchmark():

    manifest = pd.read_csv(
        BENCHMARK_DIR / "selected_videos.csv"
    )

    if len(manifest) != 40:
        raise ValueError("Expected 40 benchmark videos.")

    manifest["local_path"] = manifest.apply(
        lambda row: (
            BENCHMARK_DIR
            / row["label"]
            / Path(row["source_path"]).name
        ),
        axis=1
    )

    if manifest["local_path"].duplicated().any():
        raise ValueError("Duplicate local video paths.")

    for path in manifest["local_path"]:
        if not path.is_file():
            raise FileNotFoundError(path)

    all_results = []

    benchmark_start = time.perf_counter()

    face_detector = create_detector(
        str(FACE_MODEL_PATH),
        confidence=0.5
    )

    try:

        for model_name in MODEL_NAMES:

            print("\n" + "=" * 60)
            print("MODEL:", model_name.upper())
            print("=" * 60)

            processor, model = load_classifier(
                model_name
            )

            for index, row in enumerate(
                manifest.itertuples(index=False),
                start=1
            ):

                video_path = row.local_path

                actual_label = (
                    "Real"
                    if row.label == "real"
                    else "Fake"
                )

                record = {
                    "model": model_name,
                    "video": row.source_path,
                    "actual": actual_label,
                    "prediction": "Error",
                    "fake_score": None,
                    "sampled_frames": 0,
                    "valid_frames": 0,
                    "suspicious_frames": 0,
                    "processing_time": None,
                    "correct": False,
                    "error": ""
                }

                try:

                    result = analyze_video(
                        video_path,
                        face_detector,
                        processor,
                        model,
                        num_frames=NUM_FRAMES,
                        padding=PADDING,
                        threshold=THRESHOLD
                    )

                    predicted_label = result["label"]

                    record.update({
                        "prediction": predicted_label,
                        "fake_score": result["fake_score"],
                        "sampled_frames": result["sampled_frames"],
                        "valid_frames": result["valid_frames"],
                        "suspicious_frames": result["suspicious_frames"],
                        "processing_time": result["processing_time"],
                        "correct": predicted_label == actual_label
                    })
                    for method, aggregation_result in (
                        result["aggregation_results"].items()
                    ):

                        record[f"{method}_prediction"] = (
                            aggregation_result["label"]
                        )

                        record[f"{method}_score"] = (
                            aggregation_result["fake_score"]
                        )
                    score = result["fake_score"]

                    score_text = (
                        f"{score:.2%}"
                        if score is not None
                        else "N/A"
                    )

                    status = (
                        "CORRECT"
                        if record["correct"]
                        else "INCORRECT"
                    )

                    print(
                        f"[{index:02d}/40] "
                        f"{video_path.name} | "
                        f"Actual: {actual_label} | "
                        f"Predicted: {predicted_label} | "
                        f"Score: {score_text} | "
                        f"{status}"
                    )

                except Exception as error:

                    record["error"] = str(error)

                    print(
                        f"[{index:02d}/40] "
                        f"ERROR: {error}"
                    )

                all_results.append(record)

                # Preserve progress after every video
                pd.DataFrame(all_results).to_csv(
                    RESULTS_DIR / "video_predictions.csv",
                    index=False
                )

            del model, processor

            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    finally:

        face_detector.close()

    elapsed = (
        time.perf_counter() - benchmark_start
    )

    print("\n----- BENCHMARK COMPLETED -----")

    print("Total predictions:", len(all_results))

    print(
        f"Total duration: {elapsed / 60:.2f} minutes"
    )

    return pd.DataFrame(all_results)

def generate_report(results):

    summaries = []

    for model_name in MODEL_NAMES:

        model_results = results[
            results["model"] == model_name
        ]

        valid = model_results[
            model_results["prediction"].isin(
                ["Real", "Fake"]
            )
        ]

        total = len(model_results)

        inconclusive = (
            model_results["prediction"]
            == "Inconclusive"
        ).sum()

        errors = (
            model_results["prediction"]
            == "Error"
        ).sum()

        summary = {
            "model": model_name,
            "total_videos": total,
            "valid_predictions": len(valid),
            "inconclusive": int(inconclusive),
            "errors": int(errors),
            "coverage": len(valid) / total,
            "overall_accuracy": (
                model_results["correct"].sum()
                / total
            ),
            "accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "auc": np.nan,
            "specificity": np.nan,
            "false_positive_rate": np.nan,
            "average_processing_time": (
                model_results["processing_time"].mean()
            )
        }

        if not valid.empty:

            y_true = (
                valid["actual"] == "Fake"
            ).astype(int)

            y_pred = (
                valid["prediction"] == "Fake"
            ).astype(int)

            y_scores = valid["fake_score"]

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            tn, fp, fn, tp = cm.ravel()

            summary.update({
                "accuracy": accuracy_score(
                    y_true, y_pred
                ),
                "precision": precision_score(
                    y_true, y_pred, zero_division=0
                ),
                "recall": recall_score(
                    y_true, y_pred, zero_division=0
                ),
                "f1": f1_score(
                    y_true, y_pred, zero_division=0
                ),
                "specificity": (
                    tn / (tn + fp)
                    if tn + fp > 0 else np.nan
                ),
                "false_positive_rate": (
                    fp / (fp + tn)
                    if fp + tn > 0 else np.nan
                )
            })

            if y_true.nunique() == 2:

                summary["auc"] = roc_auc_score(
                    y_true, y_scores
                )

            print(f"\n----- {model_name.upper()} -----")

            print("Confusion matrix:")
            print(cm)

        summaries.append(summary)

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        RESULTS_DIR / "model_comparison.csv",
        index=False
    )

    print("\n----- MODEL COMPARISON -----")

    print(
        comparison.round(4).to_string(index=False)
    )

    return comparison

def visualize_results(results):

    # 1. Confusion matrices
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, model_name in zip(axes, MODEL_NAMES):

        subset = results[
            (results["model"] == model_name)
            & results["prediction"].isin(
                ["Real", "Fake"]
            )
        ]

        cm = confusion_matrix(
            subset["actual"],
            subset["prediction"],
            labels=["Real", "Fake"]
        )

        ax.imshow(
            cm, cmap="Blues",
            vmin=0, vmax=20
        )

        for i in range(2):
            for j in range(2):

                ax.text(
                    j, i, cm[i, j],
                    ha="center",
                    va="center",
                    fontsize=20,
                    color="white" if cm[i, j] > 10
                    else "black"
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Real", "Fake"])
        ax.set_yticklabels(["Real", "Fake"])

        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(model_name)

    plt.suptitle(
        "Celeb-DF v2 — Video Confusion Matrices"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrices.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 2. Model comparison
    comparison = pd.read_csv(
        RESULTS_DIR / "model_comparison.csv"
    )

    comparison.set_index("model")[
        ["accuracy", "precision",
         "recall", "f1", "auc"]
    ].plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.axhline(
        0.5,
        linestyle="--",
        color="gray"
    )

    plt.title("Video Benchmark — Model Comparison")
    plt.ylabel("Metric Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=0)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "model_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    # 3. Fake score distributions
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, model_name in zip(axes, MODEL_NAMES):

        subset = results[
            results["model"] == model_name
        ]

        real_scores = subset.loc[
            subset["actual"] == "Real",
            "fake_score"
        ].dropna()

        fake_scores = subset.loc[
            subset["actual"] == "Fake",
            "fake_score"
        ].dropna()

        ax.hist(
            real_scores,
            bins=np.linspace(0, 1, 11),
            alpha=0.6,
            label="Actual Real",
            color="green"
        )

        ax.hist(
            fake_scores,
            bins=np.linspace(0, 1, 11),
            alpha=0.6,
            label="Actual Fake",
            color="red"
        )

        ax.axvline(
            THRESHOLD,
            linestyle="--",
            color="black"
        )

        ax.set_title(model_name)
        ax.set_xlabel("Video Fake Score")
        ax.set_ylabel("Number of Videos")
        ax.legend()

    plt.suptitle("Video Fake Score Distributions")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "score_distributions.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("All benchmark graphs saved.")

def visualize_examples(results):

    fig, axes = plt.subplots(
        3, 4, figsize=(17, 12)
    )

    categories = [
        ("Real", "Real", "True Negative"),
        ("Real", "Fake", "False Positive"),
        ("Fake", "Real", "False Negative"),
        ("Fake", "Fake", "True Positive")
    ]

    for row, model_name in enumerate(MODEL_NAMES):

        for col, (actual, predicted, category) in enumerate(
            categories
        ):

            ax = axes[row, col]
            ax.axis("off")

            subset = results[
                (results["model"] == model_name)
                & (results["actual"] == actual)
                & (results["prediction"] == predicted)
            ]

            if subset.empty:

                ax.set_title(
                    f"{model_name}\n{category}\n"
                    "No example available"
                )

                continue

            example = subset.iloc[0]

            video_path = (
                BENCHMARK_DIR
                / actual.lower()
                / Path(example["video"]).name
            )

            cap = cv2.VideoCapture(str(video_path))

            try:

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                cap.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    total_frames // 2
                )

                success, frame = cap.read()

            finally:
                cap.release()

            if success:

                rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                ax.imshow(rgb)

            correct = actual == predicted

            ax.set_title(
                f"{model_name}\n"
                f"{category}\n"
                f"Actual: {actual} | Pred: {predicted}\n"
                f"Video fake score: "
                f"{example['fake_score']:.2%}",
                color="green" if correct else "red",
                fontsize=11
            )

    plt.suptitle(
        "Celeb-DF v2 — Model Successes and Failures",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "success_failure_examples.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Success and failure examples saved.")

def compare_aggregation_methods(results):

    summaries = []

    methods = [
        "mean",
        "majority",
        "maximum"
    ]

    for model_name in MODEL_NAMES:

        subset = results[
            results["model"] == model_name
        ]

        for method in methods:

            prediction_col = f"{method}_prediction"
            score_col = f"{method}_score"

            valid = subset[
                subset[prediction_col].isin(
                    ["Real", "Fake"]
                )
            ]

            total = len(subset)

            summary = {
                "model": model_name,
                "aggregation": method,
                "coverage": len(valid) / total,
                "inconclusive_or_failed": total - len(valid),
                "overall_accuracy": (
                    (valid["actual"] ==
                     valid[prediction_col]).sum()
                    / total
                ),
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "auc": np.nan,
                "false_positive_rate": np.nan
            }

            if not valid.empty:

                y_true = (
                    valid["actual"] == "Fake"
                ).astype(int)

                y_pred = (
                    valid[prediction_col] == "Fake"
                ).astype(int)

                y_scores = valid[score_col]

                cm = confusion_matrix(
                    y_true,
                    y_pred,
                    labels=[0, 1]
                )

                tn, fp, fn, tp = cm.ravel()

                summary.update({
                    "accuracy": accuracy_score(
                        y_true, y_pred
                    ),
                    "precision": precision_score(
                        y_true, y_pred,
                        zero_division=0
                    ),
                    "recall": recall_score(
                        y_true, y_pred,
                        zero_division=0
                    ),
                    "f1": f1_score(
                        y_true, y_pred,
                        zero_division=0
                    ),
                    "false_positive_rate": (
                        fp / (fp + tn)
                        if fp + tn > 0
                        else np.nan
                    )
                })

                if y_true.nunique() == 2:

                    summary["auc"] = roc_auc_score(
                        y_true, y_scores
                    )

            summaries.append(summary)

    comparison = pd.DataFrame(summaries)

    comparison.to_csv(
        RESULTS_DIR / "aggregation_comparison.csv",
        index=False
    )

    print("\n----- AGGREGATION COMPARISON -----")

    print(
        comparison.round(4).to_string(index=False)
    )

    return comparison

def visualize_aggregation(comparison):

    metrics = [
        "overall_accuracy",
        "f1",
        "false_positive_rate"
    ]

    titles = [
        "Overall Accuracy",
        "F1-score",
        "False Positive Rate"
    ]

    fig, axes = plt.subplots(
        1, 3, figsize=(18, 5)
    )

    for ax, metric, title in zip(
        axes, metrics, titles
    ):

        pivot = comparison.pivot(
            index="model",
            columns="aggregation",
            values=metric
        )

        pivot = pivot.reindex(
            columns=["mean", "majority", "maximum"]
        )

        pivot.plot(
            kind="bar",
            ax=ax,
            width=0.8
        )

        ax.set_title(title)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("")
        ax.set_ylabel("Score")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(title="Aggregation")

    plt.suptitle(
        "Comparison of Video Aggregation Strategies"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "aggregation_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()

    print("Aggregation comparison graph saved.")

def analyze_model_disagreements(results):

    predictions = results.pivot(
        index=["video", "actual"],
        columns="model",
        values="prediction"
    ).reset_index()

    scores = results.pivot(
        index=["video", "actual"],
        columns="model",
        values="fake_score"
    ).reset_index()

    scores = scores.rename(columns={
        name: f"{name}_score"
        for name in MODEL_NAMES
    })

    comparison = predictions.merge(
        scores,
        on=["video", "actual"]
    )

    comparison["models_agree"] = (
        comparison[MODEL_NAMES].nunique(axis=1)
        == 1
    )

    disagreements = comparison[
        ~comparison["models_agree"]
    ]

    all_wrong = comparison[
        comparison[MODEL_NAMES].ne(
            comparison["actual"],
            axis=0
        ).all(axis=1)
    ]

    all_correct = comparison[
        comparison[MODEL_NAMES].eq(
            comparison["actual"],
            axis=0
        ).all(axis=1)
    ]

    comparison.to_csv(
        RESULTS_DIR / "prediction_comparison.csv",
        index=False
    )

    disagreements.to_csv(
        RESULTS_DIR / "model_disagreements.csv",
        index=False
    )

    print("\n----- MODEL AGREEMENT ANALYSIS -----")

    print("Total videos:", len(comparison))
    print("All models correct:", len(all_correct))
    print("All models wrong:", len(all_wrong))
    print("Models disagree:", len(disagreements))

    print("\n----- DISAGREEMENT EXAMPLES -----")

    columns = ["video", "actual"] + MODEL_NAMES

    print(
        disagreements[columns]
        .to_string(index=False)
    )

    return comparison

# -----------------------------------
# Main
# -----------------------------------

if __name__ == "__main__":

    results = pd.read_csv(
        RESULTS_DIR / "video_predictions.csv"
    )

    comparison = generate_report(results)

    aggregation_comparison = (
        compare_aggregation_methods(results)
    )

    visualize_aggregation(
        aggregation_comparison
    )

    analyze_model_disagreements(results)