import os
import cv2 as cv
import torch
from torchvision.transforms import v2

# Picks the first extracted frame automatically
frames = sorted(os.listdir("frames")) if os.path.exists("frames") else []
if not frames:
    print("Run video_to_frames.py first so there is an image in frames/.")
    exit()

img_path = os.path.join("frames", frames[0])
img_bgr = cv.imread(img_path)
print("Loaded BGR shape (H, W, C):", img_bgr.shape)

# Convert BGR -> RGB
img_rgb = cv.cvtColor(img_bgr, cv.COLOR_BGR2RGB)

# Convert NumPy array to PyTorch tensor (C, H, W)
tensor = torch.from_numpy(img_rgb).permute(2, 0, 1)

# Apply Torchvision v2 preprocessing
transform = v2.Compose([
    v2.Resize((224, 224), antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

processed_tensor = transform(tensor)
print("Processed Tensor shape (C, H, W):", processed_tensor.shape)
print("Dtype:", processed_tensor.dtype)