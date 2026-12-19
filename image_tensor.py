import cv2
import torch
import numpy as np

# Read image
img = cv2.imread("samples/images/test.jpg")

if img is None:
    print("Image not found!")
    exit()

# Convert BGR to RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Convert NumPy array to tensor
tensor = torch.from_numpy(img)

print("Original tensor shape:", tensor.shape)

# Change HWC to CHW
tensor = tensor.permute(2, 0, 1)

print("New tensor shape:", tensor.shape)

# Convert to float
tensor = tensor.float()

# Normalize pixel values
tensor = tensor / 255.0

print("Final tensor shape:", tensor.shape)
print("Final data type:", tensor.dtype)
print("Minimum value:", tensor.min().item())
print("Maximum value:", tensor.max().item())