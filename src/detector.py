import glob
import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_NAME = MODEL_NAME = "drishyabhandula/deepfake-detector-vit-v1"


def load_model(model_name=MODEL_NAME):
    """Download (first time only) and load a deepfake model and its preprocessor."""
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name)
    model.eval()
    return processor, model


def predict(face_bgr, processor, model):
    """Return a dict like {'Real': 0.13, 'Fake': 0.87} for one BGR face crop."""
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(face_rgb)

    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = logits.softmax(dim=1)[0]

    result = {}
    for i, p in enumerate(probs):
        label = model.config.id2label[i]
        result[label] = p.item()
    return result


def fake_probability(scores):
    """Find the 'fake' probability, whatever the model calls that label."""
    for label, p in scores.items():
        if "fake" in label.lower():
            return p
    raise ValueError(f"No fake label found in {list(scores)}")


if __name__ == "__main__":
    processor, model = load_model()
    print("Labels:", model.config.id2label)
    print(processor)

    for path in sorted(glob.glob("data/faces/*.jpg")):
        face = cv2.imread(path)
        scores = predict(face, processor, model)
        best = max(scores, key=scores.get)
        details = ", ".join(f"{label} {p:.1%}" for label, p in scores.items())
        print(f"{path:<40} → {best:<6} ({details})")
