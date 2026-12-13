from abc import ABC, abstractmethod

import numpy as np
import torch


def pick_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class DeepfakeModel(ABC):
    name: str

    @abstractmethod
    def _fake_prob(self, batch: list) -> torch.Tensor:
        """batch: list of RGB uint8 (H, W, 3) arrays -> P(fake), shape (N,)."""

    def predict_fake_prob(self, crops: list, batch_size: int = 16) -> np.ndarray:
        out = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch_size):
                out.append(self._fake_prob(crops[i:i + batch_size]).float().cpu().numpy())
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)