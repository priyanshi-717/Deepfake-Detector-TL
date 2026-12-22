
from deepfake_dataset import DeepfakeDataset

# Load training dataset
dataset = DeepfakeDataset("data/dataset/train")

print("Dataset loaded successfully!")
print("Total images:", len(dataset))

# Load one image
image, label = dataset[0]

print("\nFirst image details:")
print("Image shape:", image.shape)
print("Image data type:", image.dtype)
print("Label:", label)
print("Minimum pixel value:", image.min().item())
print("Maximum pixel value:", image.max().item())
