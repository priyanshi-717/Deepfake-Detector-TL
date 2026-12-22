import cv2
import torch
import os

os.makedirs("week1/sample_outputs", exist_ok=True)

# 1. Load image using OpenCV (loads in BGR format by default)
img_bgr = cv2.imread("sample.jpg")
if img_bgr is None:
    raise FileNotFoundError("Place a 'sample.jpg' file in the main project folder first.")

print("1. Original Image Dimensions (Height, Width, Channels):", img_bgr.shape)

# 2. Color Conversion: BGR to RGB
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
print("2. Converted BGR -> RGB successfully.")

# 3. Resize image to 224x224 (standard input size for CNNs and Vision Transformers)
img_resized = cv2.resize(img_rgb, (224, 224))
print("3. Resized Image Dimensions:", img_resized.shape)

# 4. Crop center region of the image [y_start:y_end, x_start:x_end]
h, w, _ = img_bgr.shape
img_cropped = img_bgr[int(h * 0.2):int(h * 0.8), int(w * 0.2):int(w * 0.8)]
cv2.imwrite("week1/sample_outputs/01_cropped_sample.jpg", img_cropped)

# 5. Convert NumPy image (H, W, C) to PyTorch Tensor (C, H, W) normalized to [0, 1]
img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
print("5. PyTorch Tensor Shape (C, H, W):", img_tensor.shape)
print("   Tensor Dtype:", img_tensor.dtype, "| Min/Max values:", img_tensor.min().item(), "/", img_tensor.max().item())

# Display original and cropped images (press any key to close windows)
cv2.imshow("Original Image (BGR)", img_bgr)
cv2.imshow("Cropped Center Region", img_cropped)
cv2.waitKey(0)
cv2.destroyAllWindows()
