
from torch.utils.data import DataLoader
from deepfake_dataset import DeepfakeDataset

# Load all three datasets
train_dataset = DeepfakeDataset("data/dataset/train")
val_dataset = DeepfakeDataset("data/dataset/val")
test_dataset = DeepfakeDataset("data/dataset/test")

# Create DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=32,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False
)

print("DataLoaders created successfully!")

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Testing batches:", len(test_loader))

# Check one training batch
images, labels = next(iter(train_loader))

print("\nFirst training batch:")
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Labels:", labels)
