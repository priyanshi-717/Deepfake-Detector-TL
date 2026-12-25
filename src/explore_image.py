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
# can also flip images sideways or upside down using ::-1 on h or w axis
img_rev = img[:, :, ::-1]
axes[2].imshow(img_rev)
axes[2].set_title("img[:, :, ::-1] ")
axes[2].axis("off")
plt.savefig("data/samples/face1_bgr_vs_rgb.png")
# plt.show()

# PART - D - crop, resize, grayscale, save
side = min(h, w)
print(f"side of square: {side}")
y1 = (h - side) // 2
y2 = y1 + side
x1 = (w - side) // 2
x2 = x1 + side
print(f"crop rows {y1}:{y2}, cols {x1}:{x2}")
crop = img[y1:y2, x1:x2]
print(f"crop shape: {crop.shape}")
plt.figure()
plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
plt.title("Crop")
plt.axis("off")
plt.show()

resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)
print(f"resized shape: {resized.shape}")
plt.figure()
plt.imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
plt.title("Resized")
plt.axis("off")
plt.show()

gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
print(f"gray shape: {gray.shape}")
print(f"gray pixel at centre: {gray[112, 112]}")  # Assuming 224x224 image
plt.figure()
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")
plt.show()

ok1 = cv2.imwrite("data/samples/crop_224.jpg", resized)  # save resized crop
ok2 = cv2.imwrite("data/samples/gray_224.jpg", gray)  # save grayscale image
print(f"Saved crop: {ok1}, saved gray: {ok2}")

stretched = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
# cv2.resize will stretch the image to fit the new size
cv2.imwrite("data/samples/stretched_224.jpg",
            stretched)  # save stretched image
