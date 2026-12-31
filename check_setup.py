
import sys
import cv2
import numpy as np
import torch
import torchvision
import mediapipe as mp
import matplotlib

print("Python:", sys.version.split()[0])
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("MediaPipe:", mp.__version__)
print("Matplotlib:", matplotlib.__version__)

print("GPU available:", torch.cuda.is_available())

print("Environment setup successful!")