from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt

img = Image.open("data/sample.jpg").convert("RGB")
arr = np.array(img)
print("NumPy shape:", arr.shape, "dtype:", arr.dtype)   # (H, W, 3) uint8
print("Top-left 3x3 red channel:\n", arr[:3, :3, 0])

# PyTorch wants (channels, H, W) with values 0-1
tensor = torch.from_numpy(arr).permute(2, 0, 1).float() / 255
print("Tensor shape:", tensor.shape, "min/max:", tensor.min().item(), tensor.max().item())

# Plot the R, G, B channels separately
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
axes[0].imshow(arr); axes[0].set_title("Original")
for i, (name, cmap) in enumerate([("Red", "Reds"), ("Green", "Greens"), ("Blue", "Blues")]):
    axes[i + 1].imshow(arr[:, :, i], cmap=cmap); axes[i + 1].set_title(name)
for ax in axes: ax.axis("off")
plt.savefig("data/channels.png", dpi=100, bbox_inches="tight")
plt.show()