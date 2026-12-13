import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from .base import DeepfakeModel, pick_device

REPO = "prithivMLmods/Deep-Fake-Detector-v2-Model"


class ViTDeepfake(DeepfakeModel):
    name = "vit_b16_dfd_v2"

    def __init__(self, device: str | None = None):
        self.device = device or pick_device()
        self.processor = AutoImageProcessor.from_pretrained(REPO)
        self.model = AutoModelForImageClassification.from_pretrained(REPO).eval().to(self.device)
        labels = {int(k): str(v).lower() for k, v in self.model.config.id2label.items()}
        fake = [i for i, l in labels.items() if "fake" in l]
        assert len(fake) == 1, f"Cannot identify the fake class from labels: {labels}"
        self.fake_idx = fake[0]
        print(f"[{self.name}] id2label={self.model.config.id2label} -> fake_idx={self.fake_idx}")

    def _fake_prob(self, batch):
        inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
        return torch.softmax(self.model(**inputs).logits, dim=1)[:, self.fake_idx]