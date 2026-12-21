"""Basic image operations for Week 1 of the deepfake detector project.

Run:
    python week1/image_processing.py --image path/to/image.jpg --output-dir outputs/image
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def process_image(image_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    height, width = image_bgr.shape[:2]
    print(f"Original dimensions: width={width}, height={height}")
    print(f"Array shape: {image_bgr.shape}, dtype: {image_bgr.dtype}")

    # OpenCV loads colour images in BGR order; convert for RGB-based tools.
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    cv2.imwrite(str(output_dir / "original_bgr.jpg"), image_bgr)
    cv2.imwrite(
        str(output_dir / "rgb_preview.jpg"),
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
    )

    # Resize while preserving the original aspect ratio.
    target_width = 640
    scale = target_width / width
    target_height = max(1, int(height * scale))
    resized = cv2.resize(image_bgr, (target_width, target_height))
    cv2.imwrite(str(output_dir / "resized.jpg"), resized)

    # Example centre crop: take the middle 80% of the image.
    crop_x1, crop_x2 = int(width * 0.1), int(width * 0.9)
    crop_y1, crop_y2 = int(height * 0.1), int(height * 0.9)
    cropped = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]
    if cropped.size:
        cv2.imwrite(str(output_dir / "center_crop.jpg"), cropped)

    # Convert HWC uint8 pixels to a CHW float tensor in the [0, 1] range.
    try:
        import torch

        tensor = torch.from_numpy(image_rgb.copy()).permute(2, 0, 1).float() / 255.0
        print(f"PyTorch tensor: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")
        print(f"Tensor value range: [{tensor.min().item():.3f}, {tensor.max().item():.3f}]")
    except ImportError:
        array_chw = np.transpose(image_rgb, (2, 0, 1)).astype(np.float32) / 255.0
        print(f"NumPy CHW array (PyTorch not installed): shape={array_chw.shape}")

    print(f"Image outputs saved to: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run basic image processing examples.")
    parser.add_argument("--image", required=True, type=Path, help="Path to an input image.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/image"))
    args = parser.parse_args()
    process_image(args.image, args.output_dir)


if __name__ == "__main__":
    main()
