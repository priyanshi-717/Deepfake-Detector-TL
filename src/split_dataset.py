import os
import shutil
import random

random.seed(42)

source_path = "data/downloaded_dataset"
destination_path = "data/dataset"

# Get all image numbers
real_folder = os.path.join(source_path, "real")
fake_folder = os.path.join(source_path, "fake")

real_files = os.listdir(real_folder)
fake_files = os.listdir(fake_folder)

# Check that both classes have matching numbers
real_numbers = {f.replace("real_", "").replace(".jpg", "") for f in real_files}
fake_numbers = {f.replace("fake_", "").replace(".jpg", "") for f in fake_files}

assert real_numbers == fake_numbers, "Real and fake image numbers do not match!"

numbers = sorted(real_numbers)
random.shuffle(numbers)

# Split numbers into train, validation and test
train_end = int(0.70 * len(numbers))
val_end = int(0.85 * len(numbers))

splits = {
    "train": numbers[:train_end],
    "val": numbers[train_end:val_end],
    "test": numbers[val_end:]
}

# Copy matching real and fake images into the same split
for split, split_numbers in splits.items():
    for label in ["real", "fake"]:
        os.makedirs(
            os.path.join(destination_path, split, label),
            exist_ok=True
        )

    for number in split_numbers:
        for label in ["real", "fake"]:
            filename = f"{label}_{number}.jpg"

            source_file = os.path.join(source_path, label, filename)
            destination_file = os.path.join(
                destination_path, split, label, filename
            )

            shutil.copy2(source_file, destination_file)

print("Dataset splitting completed!")

for split, split_numbers in splits.items():
    print(f"{split}: {len(split_numbers)} pairs")
    print(f"  Real: {len(split_numbers)}")
    print(f"  Fake: {len(split_numbers)}")