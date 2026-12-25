
import os
from collections import Counter
from PIL import Image

DATASET_DIR = "dataset_download"

folders = {
    "TRAIN FAKE": "train/train/fake",
    "TRAIN REAL": "train/train/real",
    "VALIDATION FAKE": "val/val/fake",
    "VALIDATION REAL": "val/val/real",
    "TEST FAKE": "test/test/fake",
    "TEST REAL": "test/test/real",
}

print("\n========== DATASET INTEGRITY CHECK ==========")

total_images = 0
total_corrupt = 0

for name, folder in folders.items():

    folder_path = os.path.join(DATASET_DIR, folder)

    valid = 0
    corrupt = 0
    formats = Counter()

    for filename in os.listdir(folder_path):

        filepath = os.path.join(folder_path, filename)

        if not os.path.isfile(filepath):
            continue

        try:
            with Image.open(filepath) as img:
                img.verify()

            valid += 1
            formats[os.path.splitext(filename)[1].lower()] += 1

        except Exception:
            corrupt += 1
            print("Corrupt image:", filepath)

    total_images += valid + corrupt
    total_corrupt += corrupt

    print(f"\n{name}")
    print("Valid images:", valid)
    print("Corrupt images:", corrupt)
    print("Formats:", dict(formats))

print("\n========== FINAL RESULTS ==========")
print("Total images:", total_images)
print("Corrupt images:", total_corrupt)
print("Valid images:", total_images - total_corrupt)
