"""HuggingFace deepfake classifier wrapper."""
import re
from typing import Dict, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

CANDIDATES = {
    "prithiv_v2": "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "dima806": "dima806/deepfake_vs_real_image_detection",
    "sdxl_detector": "Organika/sdxl-detector",
    "ashish_vit": "ashish-001/deepfake-detection-using-ViT",
}

FAKE_TOKENS = {"fake", "deepfake", "artificial", "ai", "generated", "synthetic", "manipulated"}
REAL_TOKENS = {"real", "realism", "human", "natural", "authentic", "genuine"}


def _tokens(label: str):
    return set(t for t in re.split(r"[^a-z0-9]+", label.lower()) if t)


def find_fake_index(id2label: Dict[int, str],
                    override: Optional[Union[int, str]] = None) -> int:
    """Return the output index that means 'fake' for a model's label map."""
    labels = {int(i): str(l) for i, l in id2label.items()}

    if override is not None:
        if isinstance(override, int):
            if override not in labels:
                raise ValueError(f"fake_label index {override} not in {labels}")
            return override
        for i, l in labels.items():
            if l.lower() == str(override).lower():
                return i
        raise ValueError(f"fake_label '{override}' not found in {labels}")

    for i, l in labels.items():
        if _tokens(l) & FAKE_TOKENS:
            return i
    if len(labels) == 2:
        for i, l in labels.items():
            if _tokens(l) & REAL_TOKENS:
                return [j for j in labels if j != i][0]
    raise ValueError(f"Cannot tell which label means fake: {labels}. Pass fake_label=...")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DeepfakeClassifier:
    def __init__(self, model_id: str, device: Optional[str] = None,
                 fake_label: Optional[Union[int, str]] = None):
        self.model_id = model_id
        self.device = device or pick_device()
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.to(self.device).eval()
        self.id2label = {int(i): l for i, l in self.model.config.id2label.items()}
        self.fake_index = find_fake_index(self.id2label, fake_label)

    def predict(self, images: Sequence[np.ndarray], batch_size: int = 8) -> np.ndarray:
        """images: RGB uint8 arrays. Returns P(fake) for each image."""
        out = []
        for i in range(0, len(images), batch_size):
            batch = [Image.fromarray(im) for im in images[i:i + batch_size]]
            inputs = self.processor(images=batch, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.inference_mode():
                logits = self.model(**inputs).logits
            probs = torch.softmax(logits.float(), dim=-1)[:, self.fake_index]
            out.extend(probs.cpu().tolist())
        return np.array(out, dtype=np.float32)

    def predict_one(self, image: np.ndarray) -> float:
        return float(self.predict([image])[0])


# Models whose config only has generic LABEL_0/LABEL_1 names: which index means fake.
# Taken from each model card; the comparison run checks it against real data.
FAKE_LABEL_OVERRIDES = {
    "ashish_vit": 0,  # card: pred == 1 -> Real, otherwise Fake
    "prithiv_v2": 0,  # config says 1 = Deepfake, but on Kaggle Test AUC is 0.055 as shipped, 0.945 flipped
}
