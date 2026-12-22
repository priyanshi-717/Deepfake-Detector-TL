
import torch
from preprocessing import preprocess_image

# Load and preprocess our test image
image = preprocess_image("data/test_images/Hayden.jpeg")

# Convert NumPy array into a PyTorch Tensor
image_tensor = torch.from_numpy(image)

# Change format from HWC to CHW
image_tensor = image_tensor.permute(2, 0, 1)

# Add batch dimension
image_tensor = image_tensor.unsqueeze(0)

print("Tensor shape:", image_tensor.shape)
print("Data type:", image_tensor.dtype)
print("Minimum value:", image_tensor.min().item())
print("Maximum value:", image_tensor.max().item())
