import cv2
import numpy as np
import torch


def load_image(image_path):
    """Load an image using OpenCV."""
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image")

    return image


def preprocess_image(image, size=(224, 224)):
    """Convert a BGR image into a normalized PyTorch tensor."""

    # Convert BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize the image
    resized = cv2.resize(rgb_image, size)

    # Normalize pixel values to [0, 1]
    normalized = resized.astype(np.float32) / 255.0

    # Convert NumPy array into PyTorch tensor
    tensor = torch.from_numpy(normalized)

    # Convert HWC to CHW
    tensor = tensor.permute(2, 0, 1)

    # Add batch dimension
    tensor = tensor.unsqueeze(0)

    return tensor
