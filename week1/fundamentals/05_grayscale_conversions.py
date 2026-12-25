
import cv2
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

# Convert BGR to grayscale
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Original shape:", image.shape)
print("Grayscale shape:", gray_image.shape)

print("Original pixel:", image[0, 0])
print("Grayscale pixel:", gray_image[0, 0])

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gray_image, cmap="gray", vmin=0, vmax=255)
plt.title("Grayscale Image")
plt.axis("off")

plt.tight_layout()
plt.show()
