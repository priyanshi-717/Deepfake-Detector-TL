
import torch

from functools import lru_cache
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = "prithivMLmods/Deep-Fake-Detector-v2-Model"


@lru_cache(maxsize=1)
def load_classifier():

    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)

    model.eval()

    return processor, model


def classify_face(image):

    processor, model = load_classifier()

    image = image.convert("RGB")

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits

    probabilities = torch.softmax(logits, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()

    predicted_class = model.config.id2label[predicted_index]

    confidence = probabilities[0][predicted_index].item() * 100

    scores = {
        model.config.id2label[i]: probabilities[0][i].item() * 100
        for i in range(probabilities.shape[1])
    }

    return predicted_class, confidence, scores
