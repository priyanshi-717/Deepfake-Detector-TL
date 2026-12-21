"""Image basics: load, inspect, color-convert, resize, crop, and tensor conversion.

Usage:
    python src/image_basics.py --image path/to/image.jpg [--show]
"""
import argparse

import cv2
import numpy as np


def load_image(path):
    """Load an image with OpenCV. Returns a BGR uint8 array of shape (H, W, 3)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def bgr_to_rgb(img):
    """OpenCV loads BGR; matplotlib/PyTorch models expect RGB."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize(img, size=(224, 224)):
    """Resize to (width, height). INTER_AREA is best when shrinking."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def center_crop(img, crop_h, crop_w):
    """Crop a (crop_h x crop_w) window from the image center using NumPy slicing."""
    h, w = img.shape[:2]
    top = max((h - crop_h) // 2, 0)
    left = max((w - crop_w) // 2, 0)
    return img[top:top + crop_h, left:left + crop_w]


def to_tensor(img_rgb):
    """HWC uint8 [0,255] -> CHW float32 [0,1] tensor, as PyTorch models expect."""
    import torch  # imported lazily so the other helpers work without PyTorch
    arr = img_rgb.astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--show", action="store_true", help="display with matplotlib")
    args = ap.parse_args()

    bgr = load_image(args.image)
    h, w, c = bgr.shape
    print(f"Shape (H, W, C): {bgr.shape}, dtype: {bgr.dtype}")
    print(f"Pixel [0,0] in BGR: {bgr[0, 0]}")

    rgb = bgr_to_rgb(bgr)
    print(f"Pixel [0,0] in RGB: {rgb[0, 0]}  (channels reversed)")

    small = resize(rgb, (224, 224))
    crop = center_crop(rgb, min(h, w) // 2, min(h, w) // 2)
    print(f"Resized: {small.shape}, center crop: {crop.shape}")

    t = to_tensor(small)
    print(f"Tensor shape (C, H, W): {tuple(t.shape)}, dtype: {t.dtype}, "
          f"min/max: {t.min():.2f}/{t.max():.2f}")

    if args.show:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(12, 4))
        for a, im, title in zip(ax, [rgb, small, crop],
                                ["Original (RGB)", "Resized 224x224", "Center crop"]):
            a.imshow(im)
            a.set_title(title)
            a.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
