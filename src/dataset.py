from pathlib import Path
from typing import Callable, List, Optional, Tuple
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


def default_transform() -> Callable[[torch.Tensor], torch.Tensor]:
    return transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def _collect_images(folder: Path) -> List[Path]:
    files: List[Path] = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(folder.rglob(f"*{ext}"))
    return sorted(set(files))


class FrameCropDataset(Dataset):
    """Loads saved face/fallback crops from a single directory with one label."""

    def __init__(
        self,
        root_dir: str | Path,
        label: int = 0,
        image_size: int = 224,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.label = label
        self.image_size = image_size
        self.samples = _collect_images(self.root_dir)
        if not self.samples:
            raise FileNotFoundError(f"No images found in {self.root_dir}")
        self.transform = transform if transform is not None else default_transform()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.samples[idx]
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(
            img_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        tensor = self.transform(tensor)
        return tensor, self.label


class BinaryAIDetectorDataset(Dataset):
    """Loads real (0) and ai (1) images from <split>/real and <split>/ai."""

    def __init__(
        self,
        split_dir: str | Path,
        image_size: int = 224,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.image_size = image_size
        self.transform = transform if transform is not None else default_transform()

        real_files = _collect_images(self.split_dir / "real")
        ai_files = _collect_images(self.split_dir / "ai")

        self.samples: List[Tuple[Path, int]] = [(p, 0) for p in real_files] + [
            (p, 1) for p in ai_files
        ]
        if not self.samples:
            raise FileNotFoundError(
                f"No real/ai images found under {self.split_dir}. "
                "Expected <split>/real and <split>/ai subfolders."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        img_bgr = cv2.imread(str(path))
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {path}")

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(
            img_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA
        )
        tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        tensor = self.transform(tensor)
        return tensor, label