"""Pretrained Hugging Face deepfake classifier: logits -> softmax -> Real/Fake scores."""
from functools import lru_cache

import cv2
import torch
from PIL import Image

MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"


@lru_cache(maxsize=1)
def load_model(name=MODEL_NAME):
    from transformers import AutoImageProcessor, AutoModelForImageClassification
    processor = AutoImageProcessor.from_pretrained(name)
    model = AutoModelForImageClassification.from_pretrained(name).eval()
    return processor, model


def scores_from_logits(logits, id2label):
    """Softmax the logits; labels containing 'fake' count as Fake, the rest as Real."""
    if not any("fake" in str(label).lower() for label in id2label.values()):
        raise ValueError(f"Cannot tell which class is fake in {list(id2label.values())}")
    probs = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1).tolist()
    scores = {"Real": 0.0, "Fake": 0.0}
    for index, p in enumerate(probs):
        key = "Fake" if "fake" in str(id2label[index]).lower() else "Real"
        scores[key] += p
    return scores


def classify(face_bgr, name=MODEL_NAME):
    """Return {'Real': p, 'Fake': p} for one BGR face crop."""
    processor, model = load_model(name)
    image = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
    inputs = processor(images=image, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits[0]
    return scores_from_logits(logits, model.config.id2label)
