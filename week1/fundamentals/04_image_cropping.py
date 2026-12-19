
import cv2
import matplotlib

import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

height, width = image.shape[:2]

# Define cropping coordinates
x1 = width // 4
y1 = height // 4

x2 = 3 * width // 4
y2 = 3 * height // 4

# Crop the image
cropped_image = image[y1:y2, x1:x2]

# Create a copy to draw the bounding box
marked_image = image.copy()

cv2.rectangle(
    marked_image,
    (x1, y1),
    (x2 - 1, y2 - 1),
    (0, 255, 0),
    2
)

print("Original shape:", image.shape)
print("Cropped shape:", cropped_image.shape)

# Display original and cropped images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(marked_image, cv2.COLOR_BGR2RGB))
plt.title("Region of Interest")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(cropped_image, cv2.COLOR_BGR2RGB))
plt.title("Cropped Image")
plt.axis("off")

plt.tight_layout()
output_dir = Path(__file__).resolve().parent.parent / "outputs"
output_dir.mkdir(exist_ok=True)
output_path = output_dir / "cropped_image.jpg"
cv2.imwrite(str(output_path), cropped_image)
print("Saved cropped image:", output_path)
plt.show()
