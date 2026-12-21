"""
Deepfake Detection Project
Module: Image Processing

This script loads an image, performs basic preprocessing
and converts it into a PyTorch tensor.
"""
import cv2
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import torch

# Create file selection window
root = Tk()
root.withdraw()

# Select image from computer
image_path = filedialog.askopenfilename(
    title="Select an image",
    filetypes=[
        ("Image files", "*.jpg *.jpeg *.png")
    ]
)

# Load image
img = cv2.imread(image_path)

if img is None:
    print("Image not selected or could not be loaded!")

else:
    print("Image dimensions:", img.shape)

    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Resize image
    resized_img = cv2.resize(img_rgb, (224, 224))

    # Display resized image
    plt.imshow(resized_img)
    plt.axis("off")
    plt.show()

    # Crop image
    cropped_img = img_rgb[50:250, 50:250]

    # Display cropped image
    plt.imshow(cropped_img)
    plt.axis("off")
    plt.show()

    # Normalize image
    normalized_img = img_rgb / 255.0

    print("Original pixel:", img_rgb[0, 0])
    print("Normalized pixel:", normalized_img[0, 0])

    # Convert NumPy array to PyTorch tensor
    img_tensor = torch.from_numpy(normalized_img)

    print("Tensor shape:", img_tensor.shape)
    print("Tensor type:", type(img_tensor))

    # Rearrange tensor dimensions
img_tensor = img_tensor.permute(2, 0, 1)
print("New tensor shape:", img_tensor.shape)

# Convert tensor to float32
img_tensor = img_tensor.float()

print("Tensor data type:", img_tensor.dtype)

# Destroy Tkinter window
root.destroy()
