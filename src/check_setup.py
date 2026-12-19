"""Quick sanity check that every Week 1 library is installed and working.

Run from the project root:
    python src/check_setup.py
"""
import sys

print(f"Python      : {sys.version.split()[0]}")

import numpy as np
print(f"NumPy       : {np.__version__}")

import cv2
print(f"OpenCV      : {cv2.__version__}")

import torch
print(f"PyTorch     : {torch.__version__}  (GPU available: {torch.cuda.is_available()})")

import torchvision
print(f"torchvision : {torchvision.__version__}")

import mediapipe as mp
print(f"MediaPipe   : {mp.__version__}")

# Tiny end-to-end check: a fake "image" -> tensor, the way later scripts will do it.
img = np.zeros((480, 640, 3), dtype=np.uint8)           # H, W, C  (OpenCV layout)
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0   # C, H, W
print(f"\nImage array shape {img.shape} -> tensor shape {tuple(tensor.shape)}")
print("All libraries loaded successfully.")
