"""Task 3: Image processing basics with OpenCV, NumPy and PyTorch.

Usage: python src/image_basics.py data/sample.jpg
"""
import os
import sys

import cv2
import numpy as np
import torch

path = sys.argv[1] if len(sys.argv) > 1 else "data/sample.jpg"
out_dir = "outputs/image_basics"
os.makedirs(out_dir, exist_ok=True)

# 1. Load image (OpenCV loads in BGR order)
img_bgr = cv2.imread(path)
if img_bgr is None:
    raise FileNotFoundError(f"Could not read image: {path}")

# 2. Dimensions
h, w, c = img_bgr.shape
print(f"Height={h}, Width={w}, Channels={c}, dtype={img_bgr.dtype}")
print("Pixel [0,0] in BGR:", img_bgr[0, 0])

# 3. BGR <-> RGB
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
print("Pixel [0,0] in RGB:", img_rgb[0, 0])

# 4. Resize
resized = cv2.resize(img_rgb, (224, 224))
print("Resized shape:", resized.shape)

# 5. Crop (center crop using NumPy slicing)
cropped = img_rgb[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
print("Cropped shape:", cropped.shape)

# 6. Image -> tensor
# NumPy image: H x W x C, uint8 in [0, 255]
# PyTorch tensor: C x H x W, float in [0, 1]
tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
print("Tensor shape:", tuple(tensor.shape))
print("Tensor min/max:", tensor.min().item(), tensor.max().item())

# Normalise with ImageNet mean/std (what pre-trained models usually expect)
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
normalised = (tensor - mean) / std
print("Normalised tensor mean:", normalised.mean().item())

# Add a batch dimension: models expect N x C x H x W
batch = normalised.unsqueeze(0)
print("Batch shape:", tuple(batch.shape))

# Save outputs (converted back to BGR because OpenCV saves in BGR)
cv2.imwrite(f"{out_dir}/original.jpg", img_bgr)
cv2.imwrite(f"{out_dir}/rgb_as_bgr_swapped.jpg", img_rgb)  # looks blue-tinted: shows why order matters
cv2.imwrite(f"{out_dir}/resized_224.jpg", cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
cv2.imwrite(f"{out_dir}/center_crop.jpg", cv2.cvtColor(cropped, cv2.COLOR_RGB2BGR))
cv2.imwrite(f"{out_dir}/grayscale.jpg", cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
print(f"Saved outputs to {out_dir}/")
