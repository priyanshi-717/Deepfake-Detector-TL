import cv2
import numpy as np
import matplotlib

import matplotlib.pyplot as plt
from pathlib import Path

image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

image = cv2.resize(image, (224, 224))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

patch_size = 16
height, width, channels = image.shape

patches = []

for y in range(0, height, patch_size):
    for x in range(0, width, patch_size):

        patch = image[
            y:y + patch_size,
            x:x + patch_size
        ]

        patches.append(patch)

patches = np.array(patches)

print("Original shape:", image.shape)
print("Number of patches:", len(patches))
print("Patches shape:", patches.shape)

flattened = patches.reshape(len(patches), -1)

print("Flattened patches:", flattened.shape)

# Display the patches
rows = height // patch_size
cols = width // patch_size

fig, axes = plt.subplots(
    rows, cols, figsize=(9, 9)
)

for i, ax in enumerate(axes.flat):
    ax.imshow(patches[i])
    ax.axis("off")

plt.subplots_adjust(wspace=0.08, hspace=0.08)
plt.show()
