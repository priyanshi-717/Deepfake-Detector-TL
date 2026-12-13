import numpy as np
import torch
import torch.nn as nn
import torchvision
from huggingface_hub import hf_hub_download

from .base import DeepfakeModel, pick_device

REPO, FILE = "Xicor9/efficientnet-b0-ffpp-c23", "efficientnet_b0_ffpp_c23.pth"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class EfficientNetB0FFPP(DeepfakeModel):
    """Empirically INVERTED vs the model card: on 45 FF++ dev clips, output index 0 behaves as 'fake'
    (AUC 0.91 vs 0.09). Keep fake_idx=1 only to reproduce the audit."""
    def __init__(self, normalize: bool = False, fake_idx: int = 0, device: str | None = None):
        self.device = device or pick_device()
        self.normalize, self.fake_idx = normalize, fake_idx
        self.name = f"effnet_b0_ffpp{'_norm' if normalize else ''}{'_asdoc' if fake_idx == 1 else ''}"
        sd = torch.load(hf_hub_download(REPO, FILE), map_location="cpu", weights_only=True)
        for k in ("state_dict", "model_state_dict"):
            if k in sd:
                sd = sd[k]
        m = torchvision.models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        m.load_state_dict(sd)
        self.model = m.eval().to(self.device)

    def _fake_prob(self, batch):
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float().div_(255).to(self.device)
        if self.normalize:
            x = (x - _MEAN.to(self.device)) / _STD.to(self.device)
        return torch.softmax(self.model(x), dim=1)[:, self.fake_idx]