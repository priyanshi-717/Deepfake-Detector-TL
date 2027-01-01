import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Update this string if your mentor approves a different model
DEFAULT_MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"

FAKE_LABELS = {"fake", "deepfake", "ai", "artificial", "spoof"}
REAL_LABELS = {"real", "realism", "human", "authentic"}


def load_classifier(model_id: str = DEFAULT_MODEL_ID):
    """Load the Hugging Face image processor and pre-trained classification model."""
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()  # Disable dropout / training-only layers for inference
    return processor, model


def _normalize_label(raw_label: str) -> str:
    cleaned = raw_label.strip().lower()
    if cleaned in FAKE_LABELS:
        return "AI-Manipulated"
    if cleaned in REAL_LABELS:
        return "Real"
    return raw_label.capitalize()


def classify_face(face_bgr, classifier_bundle) -> dict:
    """Run Preprocessing -> Forward Pass (Logits) -> Softmax -> Prediction on one face crop."""
    processor, model = classifier_bundle

    # 1. Convert OpenCV BGR crop to RGB PIL Image
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(face_rgb)

    # 2. Preprocess (resize, normalize, convert to PyTorch tensor)
    inputs = processor(images=pil_image, return_tensors="pt")

    # 3. Inference without gradient tracking
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits  # Raw unnormalized scores from the classification head

    # 4. Convert logits into probabilities summing to 1.0 using Softmax
    probabilities = torch.softmax(logits, dim=-1)[0]

    scores = {}
    for class_idx, prob in enumerate(probabilities):
        raw_label = model.config.id2label[class_idx]
        scores[_normalize_label(raw_label)] = float(prob.item())

    top_label = max(scores, key=scores.get)
    return {
        "label": top_label,
        "confidence": scores[top_label],
        "scores": scores,
        "raw_logits": [round(x, 4) for x in logits[0].tolist()],
    }