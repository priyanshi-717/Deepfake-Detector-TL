import cv2
import numpy as np
import csv

from pathlib import Path
from PIL import Image
from classifier import classify_face
from video_processor import extract_frames


def classify_full_frame_video(video_path, num_samples=10):

    frames = extract_frames(video_path, num_samples)

    frame_scores = []

    for idx, frame in frames:

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(frame_rgb)

        label, confidence, scores = classify_face(image)

        frame_scores.append(scores["Deepfake"])

    if not frame_scores:
        return "Inconclusive", None

    video_score = float(np.mean(frame_scores))

    prediction = (
        "Deepfake" if video_score >= 50
        else "Realism"
    )

    return prediction, video_score


if __name__ == "__main__":

    with open("evaluation_results.csv", encoding="utf-8") as file:
        baseline = list(csv.DictReader(file))

    real_videos = [
        row for row in baseline
        if row["actual"] == "Realism"
    ][:5]

    fake_videos = [
        row for row in baseline
        if row["actual"] == "Deepfake"
    ][:5]

    test_videos = real_videos + fake_videos

    crop_correct = 0
    full_correct = 0

    for row in test_videos:

        actual = row["actual"]

        folder = (
            "videos_real" if actual == "Realism"
            else "videos_fake"
        )

        path = Path("dataset") / folder / row["video"]

        prediction, score = classify_full_frame_video(
            str(path), 10
        )

        crop_correct += int(row["predicted"] == actual)

        full_correct += int(prediction == actual)

        print("\nVideo:", row["video"])
        print("Actual:", actual)

        print("Cropped prediction:", row["predicted"])
        print("Cropped score:", row["deepfake_score"])

        print("Full-frame prediction:", prediction)
        print("Full-frame score:", score)

    total = len(test_videos)

    print("\n===== COMPARISON SUMMARY =====")

    print(f"Cropped accuracy: {crop_correct / total * 100:.2f}%")
    print(f"Full-frame accuracy: {full_correct / total * 100:.2f}%")