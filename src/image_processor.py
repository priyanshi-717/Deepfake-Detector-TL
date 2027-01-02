"""image processing utilities: loading, BGR/RGB conversion, resizing, cropping, and tensor conversion."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Load an image from disk in OpenCV's default BGR channel order."""
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not decode image (invalid or unsupported file): {image_path}")
    return image_bgr


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to standard RGB order."""
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(image_rgb: np.ndarray) -> np.ndarray:
    """Convert an RGB image back to BGR order (needed before cv2.imwrite)."""
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)


def resize_image(image: np.ndarray, size: tuple[int, int] = (224, 224)) -> np.ndarray:
    """Resize an image to (width, height), using INTER_AREA when downscaling."""
    in_h, in_w = image.shape[:2]
    out_w, out_h = size
    interpolation = cv2.INTER_AREA if (out_w < in_w or out_h < in_h) else cv2.INTER_LINEAR
    return cv2.resize(image, (out_w, out_h), interpolation=interpolation)


def center_crop(image: np.ndarray, crop_fraction: float = 0.6) -> np.ndarray:
    """Return a centered crop covering `crop_fraction` of the height and width."""
    if not 0.0 < crop_fraction <= 1.0:
        raise ValueError("crop_fraction must be in (0.0, 1.0]")

    height, width = image.shape[:2]
    crop_h = max(1, int(height * crop_fraction))
    crop_w = max(1, int(width * crop_fraction))
    y1 = (height - crop_h) // 2
    x1 = (width - crop_w) // 2
    return image[y1 : y1 + crop_h, x1 : x1 + crop_w].copy()


def image_to_tensor(image_rgb: np.ndarray) -> torch.Tensor:
    """Convert an (H, W, C) uint8 RGB array into a (C, H, W) float32 tensor in [0.0, 1.0]."""
    contiguous = np.ascontiguousarray(image_rgb)
    return torch.from_numpy(contiguous).permute(2, 0, 1).to(torch.float32) / 255.0


def find_default_image(samples_dir: Path) -> Path:
    """Pick the first supported image inside data/samples/."""
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        matches = sorted(samples_dir.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No sample image found in {samples_dir}. Add a .jpg/.png portrait image and re-run."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and preprocess a sample image.")
    parser.add_argument("--image", type=Path, default=None, help="Path to an input image.")
    parser.add_argument("--size", type=int, default=224, help="Square resize width/height.")
    args = parser.parse_args()

    image_path = args.image if args.image is not None else find_default_image(Path("data/samples"))
    out_dir = Path("outputs/visuals")
    out_dir.mkdir(parents=True, exist_ok=True)

    bgr = load_image_bgr(image_path)
    rgb = bgr_to_rgb(bgr)
    resized_rgb = resize_image(rgb, size=(args.size, args.size))
    cropped_rgb = center_crop(rgb, crop_fraction=0.6)
    tensor = image_to_tensor(resized_rgb)

    print(f"Input file:          {image_path}")
    print(f"BGR shape & dtype:   {bgr.shape} (H, W, C), {bgr.dtype}")
    print(f"Top-left BGR pixel:  {bgr[0, 0].tolist()}")
    print(f"Top-left RGB pixel:  {rgb[0, 0].tolist()}  (B and R swapped)")
    print(f"Resized RGB shape:   {resized_rgb.shape}")
    print(f"Center crop shape:   {cropped_rgb.shape}")
    print(f"PyTorch tensor:      shape={tuple(tensor.shape)} (C, H, W), dtype={tensor.dtype}, "
          f"min={tensor.min().item():.4f}, max={tensor.max().item():.4f}")

    cv2.imwrite(str(out_dir / "week1_resized.jpg"), rgb_to_bgr(resized_rgb))
    cv2.imwrite(str(out_dir / "week1_center_crop.jpg"), rgb_to_bgr(cropped_rgb))
    print(f"Saved outputs to:    {out_dir}")


if __name__ == "__main__":
    main()