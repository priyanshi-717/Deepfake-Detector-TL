import cv2
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

edge_kernel = np.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
], dtype=np.float32)

sharpen_kernel = np.array([
    [ 0, -1,  0],
    [-1,  5, -1],
    [ 0, -1,  0]
], dtype=np.float32)

blur_kernel = np.ones((3, 3), dtype=np.float32) / 9

# Apply filters
edges = cv2.filter2D(gray, cv2.CV_32F, edge_kernel)
edges = np.abs(edges)

sharpened = cv2.filter2D(gray, -1, sharpen_kernel)
blurred = cv2.filter2D(gray, -1, blur_kernel)

images = [gray, edges, sharpened, blurred]
titles = ["Original", "Edge Detection", "Sharpened", "Blurred"]

plt.figure(figsize=(12, 8))

for i in range(4):
    plt.subplot(2, 2, i + 1)
    plt.imshow(images[i], cmap="gray")
    plt.title(titles[i])
    plt.axis("off")

plt.tight_layout()
plt.show()
