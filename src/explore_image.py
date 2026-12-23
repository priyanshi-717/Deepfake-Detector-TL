import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt

IMAGE_PATH = "data/samples/face1.jpg"

# PART A - load and inspect the image
img = cv2.imread(IMAGE_PATH)
if img is None:
    print("Could not read", IMAGE_PATH)
    sys.exit()

print(f"Image shape: {img.shape}")
print(f"Image dtype: {img.dtype}")
print(f"Image min: {img.min()}")
print(f"Image max: {img.max()}")

h, w = img.shape[:2]

print(f"Pixel at top-left: {img[0, 0]}")
print(f"Pixel at center: {img[h // 2, w // 2]}")


# PART B - BGR -> RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
print(f"Centre pixel(BGR) : {img[h // 2, w // 2]}")
print(f"Centre pixel(RGB) : {img_rgb[h // 2, w // 2]}")

# PART C - show BGR vs RGB side by side
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
axes[0].imshow(img)
axes[0].set_title("BGR (wrong)")
axes[0].axis("off")
axes[1].imshow(img_rgb)
axes[1].set_title("RGB (correct)")
axes[1].axis("off")
img_rev = img[:, :, ::-1]
axes[2].imshow(img_rev)
axes[2].set_title("img[:, :, ::-1] ")
axes[2].axis("off")
plt.savefig("data/samples/face1_bgr_vs_rgb.png")
plt.show()
