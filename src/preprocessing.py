"""Stage 3: Padded face cropping, resizing to 224x224, and PyTorch tensor conversion."""

from __future__ import annotations

import cv2
import numpy as np
import torch

from src.face_detector import BoundingBox

# Standard ImageNet statistics (configurable for HuggingFace processors in Week 2).
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def expand_and_clamp_box(
    box: BoundingBox,
    frame_width: int,
    frame_height: int,
    padding_ratio: float = 0.20,
) -> tuple[int, int, int, int]:
    """Expand a bounding box by ``padding_ratio`` on each side and clamp to frame bounds.

    Adding 15-20% padding preserves jawline, chin, and hairline blending artifacts
    that deepfake classifiers frequently rely on.

    Returns:
        Clamped ``(x1, y1, x2, y2)`` integer pixel coordinates.
    """
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(
            f"Frame dimensions must be positive, got ({frame_width}, {frame_height})"
        )
    if padding_ratio < 0:
        raise ValueError(f"padding_ratio must be non-negative, got {padding_ratio}")

    pad_x = int(round(box.width * padding_ratio))
    pad_y = int(round(box.height * padding_ratio))

    x1 = max(0, box.x - pad_x)
    y1 = max(0, box.y - pad_y)
    x2 = min(frame_width, box.x + box.width + pad_x)
    y2 = min(frame_height, box.y + box.height + pad_y)

    if x2 <= x1 or y2 <= y1:
        raise ValueError(
            f"Clamped box is empty ({x1}, {y1}, {x2}, {y2}) for "
            f"box={box} and frame=({frame_width}, {frame_height})"
        )

    return x1, y1, x2, y2


def crop_face(
    rgb_frame: np.ndarray,
    box: BoundingBox,
    padding_ratio: float = 0.20,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Crop a face from an RGB frame with clamped padding.

    Returns:
        Tuple of ``(cropped_rgb_copy, (x1, y1, x2, y2))``.
    """
    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {rgb_frame.shape}")

    frame_h, frame_w = rgb_frame.shape[:2]
    x1, y1, x2, y2 = expand_and_clamp_box(
        box=box,
        frame_width=frame_w,
        frame_height=frame_h,
        padding_ratio=padding_ratio,
    )
    return rgb_frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def resize_face(
    face_rgb: np.ndarray,
    target_size: tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Resize a cropped RGB face image to ``target_size`` (width, height)."""
    target_w, target_h = target_size
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size must be positive, got {target_size}")

    src_h, src_w = face_rgb.shape[:2]
    interpolation = (
        cv2.INTER_AREA if (src_w > target_w or src_h > target_h) else cv2.INTER_LINEAR
    )
    return cv2.resize(face_rgb, (target_w, target_h), interpolation=interpolation)


def face_to_tensor(
    face_rgb: np.ndarray,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Convert an RGB uint8 face image (H, W, 3) to a normalized float32 tensor (3, H, W)."""
    if face_rgb.ndim != 3 or face_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB face image, got shape {face_rgb.shape}")

    tensor = torch.from_numpy(np.ascontiguousarray(face_rgb)).permute(2, 0, 1).float()
    tensor = tensor / 255.0

    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    return (tensor - mean_t) / std_t


def faces_to_batch_tensor(
    faces_rgb: list[np.ndarray],
    target_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Resize and stack RGB face crops into a ``(Batch, 3, H, W)`` float32 tensor."""
    target_w, target_h = target_size
    if not faces_rgb:
        return torch.empty((0, 3, target_h, target_w), dtype=torch.float32)

    tensors = [
        face_to_tensor(resize_face(face, target_size=target_size), mean=mean, std=std)
        for face in faces_rgb
    ]
    return torch.stack(tensors, dim=0)
