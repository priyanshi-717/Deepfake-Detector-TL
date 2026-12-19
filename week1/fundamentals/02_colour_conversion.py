
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title("BGR displayed as RGB")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(rgb_image)
plt.title("Correct RGB Image")
plt.axis("off")

plt.tight_layout()
plt.show()
