"""Download a small, fixed subset of FaceForensics++ (C23) from Kaggle into data/ff_c23/.

Subset: the first 20 videos (by ID) of `original` and of `Deepfakes`, plus their csv files.
The first N original IDs and the first N Deepfakes files share the same ID prefix, so they
form matched real/fake pairs (e.g. original/000.mp4 and Deepfakes/000_003.mp4).

One-time setup (needs a free Kaggle account; create an API token in Kaggle > Settings > API):
    pip install kagglehub
    python -c "import kagglehub; kagglehub.login()"

Run from the repository root:
    python src/download_subset.py

The data is for non-commercial research/education only. Do not commit data/ (it is in .gitignore).
"""
import csv
import os
import shutil

import kagglehub

DATASET = "xdxd003/ff-c23"
ROOT = "FaceForensics++_C23"          # top-level folder inside the Kaggle dataset
OUT = os.path.join("data", "ff_c23")  # where the files are saved

# The first 20 files of the Deepfakes folder, copied from the Kaggle file listing.
# Names are <target video>_<video the face was taken from>.
FAKES = [
    "000_003", "001_870", "002_006", "003_000", "004_982",
    "005_010", "006_002", "007_132", "008_990", "009_027",
    "010_005", "011_805", "012_026", "013_883", "014_790",
    "015_919", "016_209", "017_803", "018_019", "019_018",
]
REALS = [f"{i:03d}" for i in range(20)]      # 000 ... 019
CSVS = ["original.csv", "Deepfakes.csv"]


def fetch(remote_path, local_dir):
    """Download one file from the dataset into local_dir (skips files that already exist)."""
    dest = os.path.join(local_dir, os.path.basename(remote_path))
    if os.path.exists(dest):
        print("already there:", dest)
        return dest
    os.makedirs(local_dir, exist_ok=True)
    cached = kagglehub.dataset_download(DATASET, path=f"{ROOT}/{remote_path}")
    if not os.path.isfile(cached):
        raise RuntimeError(f"Expected a file but got: {cached}")
    shutil.copy2(cached, dest)
    print("saved:", dest)
    return dest


def main():
    rows = []   # (path, label, pair_id): label 0 = real, 1 = fake
    for name in REALS:
        p = fetch(f"original/{name}.mp4", os.path.join(OUT, "original"))
        rows.append((p, 0, name))
    for name in FAKES:
        p = fetch(f"Deepfakes/{name}.mp4", os.path.join(OUT, "Deepfakes"))
        rows.append((p, 1, name.split("_")[0]))
    for name in CSVS:
        fetch(f"csv/{name}", os.path.join(OUT, "csv"))

    # A simple list of the subset with labels, for the evaluation script.
    with open(os.path.join(OUT, "subset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "pair_id"])
        w.writerows(rows)
    print(f"Done: {len(REALS)} real + {len(FAKES)} fake videos in {OUT}/")


if __name__ == "__main__":
    main()