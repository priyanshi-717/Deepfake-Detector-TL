"""Basic image operations: load, convert, resize, crop, tensor."""

import cv2
import torch
import matplotlib.pyplot as plt


def load_image(path):
    """Load an image from disk. Returns a BGR NumPy array."""
    img = cv2.imread(path)                       # TODO 1
    if img is None:                              # TODO 2: imread returns None on a bad path
        raise FileNotFoundError(f"Could not load image: {path}")
    return img


def show_image(img_rgb, title="Image"):
    """Display an RGB image with matplotlib."""
    plt.imshow(img_rgb)
    plt.title(title)
    plt.axis("off")
    plt.show()


def bgr_to_rgb(img_bgr):
    """Convert BGR to RGB."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)          # TODO 3


def resize_image(img, width, height):
    """Resize to (width, height)."""
    return cv2.resize(img, (width, height))                  # TODO 4


def crop_image(img, x1, y1, x2, y2):
    """Crop using NumPy slicing: rows are y, columns are x."""
    return img[y1:y2, x1:x2]                                 # TODO 5


def to_tensor(img_rgb):
    """Convert an (H, W, 3) uint8 RGB array to a (3, H, W) float tensor in [0, 1]."""
    return torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255   # TODO 6


if __name__ == "__main__":
    img = load_image("data/sample_images/plane image.jpeg")
    print("BGR shape:", img.shape, "dtype:", img.dtype)

    rgb = bgr_to_rgb(img)
    show_image(rgb, "Original")

    # TODO 7
    h, w, c = img.shape
    print(f"Height: {h}, Width: {w}, Channels: {c}")

    # TODO 8
    small = resize_image(rgb, 224, 224)
    show_image(small, "Resized 224x224")

    # TODO 9: center half
    crop = crop_image(rgb, w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    show_image(crop, "Center crop")

    # TODO 10
    t = to_tensor(rgb)
    print("Tensor shape:", t.shape, "min:", t.min().item(), "max:", t.max().item())