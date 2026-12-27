
import os
import hashlib
from PIL import Image
from collections import defaultdict

DATASET_DIR = "dataset_v2/processed"

SPLITS = ["train", "val"]
CLASSES = ["fake", "real"]

def get_hash(image_path):
    """Generate a hash to identify exact duplicate files."""
    sha256 = hashlib.sha256()

    with open(image_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def audit_dataset():
    counts = defaultdict(int)
    corrupt = []
    hashes = defaultdict(list)

    print("\n========== DATASET AUDIT ==========\n")

    for split in SPLITS:
        for label in CLASSES:
            folder = os.path.join(DATASET_DIR, split, label)

            if not os.path.isdir(folder):
                print(f"Missing folder: {folder}")
                continue

            for filename in os.listdir(folder):
                path = os.path.join(folder, filename)

                if not os.path.isfile(path):
                    continue

                if not filename.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".webp", ".bmp")
                ):
                    continue

                try:
                    with Image.open(path) as image:
                        image.verify()

                    image_hash = get_hash(path)
                    hashes[image_hash].append(
                        (split, label, filename)
                    )
                    counts[(split, label)] += 1

                except Exception:
                    corrupt.append(path)

    for split in SPLITS:
        print(f"\n{split.upper()}")

        for label in CLASSES:
            print(f"{label.upper()}: {counts[(split, label)]}")

    duplicates = {
        h: files for h, files in hashes.items()
        if len(files) > 1
    }

    cross_split = []

    for files in duplicates.values():
        splits = {item[0] for item in files}
        if len(splits) > 1:
            cross_split.append(files)

    print("\n========== AUDIT SUMMARY ==========")
    print("Corrupt images:", len(corrupt))
    print("Duplicate groups:", len(duplicates))
    print("Cross-split duplicate groups:", len(cross_split))

    if corrupt:
        print("\nFirst 10 corrupt files:")
        for path in corrupt[:10]:
            print(path)

    if cross_split:
        print("\nWARNING: Exact duplicate images occur across splits.")

    print("\nAudit completed.")


if __name__ == "__main__":
    audit_dataset()
