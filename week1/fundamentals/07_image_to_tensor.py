
import cv2
import torch
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

# Step 1: Load image
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

print("Original image shape:", image.shape)

# Step 2: Resize
image = cv2.resize(image, (224, 224))

print("Resized image shape:", image.shape)

# Step 3: Convert BGR to RGB
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 4: Convert NumPy array to tensor
tensor = torch.from_numpy(image)

print("\nInitial tensor shape:", tensor.shape)
print("Initial data type:", tensor.dtype)

# Step 5: Convert HWC to CHW
tensor = tensor.permute(2, 0, 1)

print("CHW tensor shape:", tensor.shape)

# Step 6: Convert to float and scale
tensor = tensor.float() / 255.0

print("New data type:", tensor.dtype)
print("Minimum value:", tensor.min().item())
print("Maximum value:", tensor.max().item())

# Step 7: Add batch dimension
tensor = tensor.unsqueeze(0)

print("\nFinal tensor shape:", tensor.shape)
print("Total values:", tensor.numel())

print("\nImage preprocessing completed!")
