
import cv2
import matplotlib

import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))
height, width = image.shape[:2]

new_width = 224
new_height = int(height * new_width / width)

preserved_image = cv2.resize(
    image,
    (new_width, new_height),
    interpolation=cv2.INTER_AREA
)

print("Aspect ratio preserved:", preserved_image.shape)

if image is None:
    raise FileNotFoundError("Could not load the image.")

# Resize the image
resized_image = cv2.resize(
    image,
    (224, 224),
    interpolation=cv2.INTER_AREA
)

print("Original shape:", image.shape)
print("Resized shape:", resized_image.shape)

# Convert images to RGB
original_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
resized_rgb = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)

# Display both images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(resized_rgb)
plt.title("Resized Image (224 x 224)")
plt.axis("off")

plt.tight_layout()
plt.show()
