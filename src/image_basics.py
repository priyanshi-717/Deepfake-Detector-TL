"""Week 1: basic image operations with OpenCV.

Run: python -m src.image_basics --image path/to/image.jpg --out docs/week1
"""
import argparse
import os

import cv2
import matplotlib

matplotlib.use("Agg")  # save to a file, so it also works without a display
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="docs/week1")
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"Could not read an image from {args.image}")
    h, w, c = bgr.shape
    print(f"Loaded {args.image}: height={h}, width={w}, channels={c}, dtype={bgr.dtype}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    cropped = rgb[top:top + side, left:left + side]  # array slicing is cropping
    print(f"Resized: {resized.shape}, centre crop: {cropped.shape}, grayscale: {gray.shape}")

    tensor = resized.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[None]
    print("Tensor shape (batch, C, H, W):", tensor.shape, "| range:", tensor.min(), "-", tensor.max())

    os.makedirs(args.out, exist_ok=True)
    panels = [("Original (RGB)", rgb), ("Grayscale", gray), ("Resized 224x224", resized),
              ("Centre crop", cropped)]
    fig, axes = plt.subplots(1, len(panels), figsize=(16, 4))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    path = os.path.join(args.out, "image_basics.png")
    fig.savefig(path, dpi=120, bbox_inches="tight", pad_inches=0.2)
    print("Saved", path)


if __name__ == "__main__":
    main()
