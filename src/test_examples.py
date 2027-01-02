"""Collect a few labelled test images and run the full Week 2 pipeline on them.

Run from the project root (downloads about 300 MB the first time):
    python src/test_examples.py

Images are saved in data/test_examples/ (not uploaded to GitHub).
Every prediction is saved in results/week3_test_examples.csv.
results/week2_test_examples.csv holds the first run, with dima806 alone.

Three groups, chosen to show where the model works and where it does not:
  openforensics  Real and fake faces from the dataset the model was trained on.
                 Some of them may be the very pictures it learned from.
  stylegan       Real FFHQ photos and StyleGAN faces: a kind of fake it never saw.
  video          Real faces from our two Week 1 sample videos.
"""
import csv
import io
from pathlib import Path

import cv2
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from detector import analyse_image, load_classifier, read_image
from face_pipeline import extract_frames, load_detector

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "data" / "test_examples"
RESULTS = ROOT / "results" / "week3_test_examples.csv"
PER_CLASS = 10           # images per group and class: enough to look at, far too few to measure accuracy


def save(folder, name, image_bytes):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(image_bytes)


def collect_openforensics():
    """Read only a few small row groups of the parquet file instead of the whole 1.8 GB."""
    path = "datasets/Hemg/deepfake-and-real-images/data/train-00004-of-00005.parquet"
    table = pq.ParquetFile(HfFileSystem().open(path))
    names = {0: "fake", 1: "real"}                     # this dataset uses 0 = Fake, 1 = Real
    found = {"fake": 0, "real": 0}
    for group in (0, table.num_row_groups - 1):        # this file starts with fakes and ends with reals
        rows = table.read_row_group(group).to_pylist()
        for i, row in enumerate(rows[:PER_CLASS]):
            label = names[row["label"]]
            save(EXAMPLES / "openforensics" / label, f"{label}_{group}_{i}.jpg", row["image"]["bytes"])
            found[label] += 1
    assert found == {"fake": PER_CLASS, "real": PER_CLASS}, found


def collect_stylegan():
    path = hf_hub_download("TheKernel01/140k-Real-and-Fake-Faces",
                           "data/test-00000-of-00002.parquet", repo_type="dataset")
    rows = pq.ParquetFile(path).read_row_group(0).to_pylist()
    found = {"real": 0, "fake": 0}
    for i, row in enumerate(rows):                     # 0 = real (FFHQ), 1 = fake (StyleGAN)
        label = ["real", "fake"][row["label"]]
        if found[label] < PER_CLASS:
            save(EXAMPLES / "stylegan" / label, f"{label}_{i}.jpg", row["image"]["bytes"])
            found[label] += 1


def collect_video_frames():
    """Every 10 seconds from both Week 1 videos. All faces in them are real."""
    for video in sorted((ROOT / "data" / "samples").glob("*.mp4")):
        for number, frame in extract_frames(video, every_seconds=10):
            ok, encoded = cv2.imencode(".jpg", frame)
            save(EXAMPLES / "video" / "real", f"{video.stem}_{number:05d}.jpg", encoded.tobytes())


def main():
    if not (EXAMPLES / "complete").exists():               # a stopped download starts again
        print("Collecting test images...")
        collect_openforensics()
        collect_stylegan()
        collect_video_frames()
        (EXAMPLES / "complete").touch()

    classifier = load_classifier()
    rows = []
    with load_detector() as face_detector:
        for path in sorted(EXAMPLES.glob("*/*/*.jpg")):
            group, truth = path.parent.parent.name, path.parent.name
            result = analyse_image(read_image(path), face_detector, classifier)
            if not result["faces"]:
                rows.append({"group": group, "file": path.name, "truth": truth, "face": "",
                             "prediction": "no face", "real": "", "fake": ""})
            for i, face in enumerate(result["faces"]):
                rows.append({"group": group, "file": path.name, "truth": truth, "face": i,
                             "prediction": {"AI-Manipulated": "fake", "Real": "real"}.get(face["label"], "not sure"),
                             "real": f"{face['real']:.3f}", "fake": f"{face['fake']:.3f}"})

    RESULTS.parent.mkdir(exist_ok=True)
    with open(RESULTS, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'group':<14}{'truth':<6}{'faces':>6}{'called real':>13}{'called fake':>13}{'not sure':>10}{'no face':>9}")
    for group in ("openforensics", "stylegan", "video"):
        for truth in ("real", "fake"):
            mine = [r for r in rows if r["group"] == group and r["truth"] == truth]
            if not mine:
                continue
            count = lambda value: sum(r["prediction"] == value for r in mine)
            faces = count("real") + count("fake") + count("not sure")
            print(f"{group:<14}{truth:<6}{faces:>6}{count('real'):>13}{count('fake'):>13}{count('not sure'):>10}{count('no face'):>9}")
    print(f"\nEvery prediction: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
