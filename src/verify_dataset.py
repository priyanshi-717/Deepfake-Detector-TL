
import os

base_path = "data/dataset"

for split in ["train", "val", "test"]:
    print(f"\n{split.upper()} DATASET")

    for label in ["real", "fake"]:
        folder = os.path.join(base_path, split, label)
        images = [
            f for f in os.listdir(folder)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"{label.capitalize()} images: {len(images)}")
