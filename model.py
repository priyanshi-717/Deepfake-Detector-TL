import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image

# Hugging Face model ID
MODEL_NAME = "sakshamkr1/deitfake-v2"

def load_model():
    print("Loading Deepfake Detection Model...")
    # Select GPU if available, otherwise use CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load image preprocessing configuration
    image_processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    # Load pretrained classification model
    model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
    # Move model to selected device
    model = model.to(device)
    # Set model to evaluation mode
    model.eval()
    print("Model loaded successfully!")
    print("Using device:", device)
    print("Available labels:", model.config.id2label)
    return image_processor, model, device


def predict_face(face, image_processor, model, device):
    face_image = Image.fromarray(face)
    inputs = image_processor(
        images=face_image,
        return_tensors="pt"
    )
    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]
    labels = model.config.id2label
    fake_index = None
    real_index = None
    for index, label in labels.items():
        normalized_label = label.lower()
        if "fake" in normalized_label:
            fake_index = int(index)
        elif "real" in normalized_label:
            real_index = int(index)
    if fake_index is None or real_index is None:
        raise ValueError(f"Unexpected model labels: {labels}")
    fake_score = probabilities[fake_index].item() * 100
    real_score = probabilities[real_index].item() * 100
    predicted_index = torch.argmax(probabilities).item()
    predicted_label = labels[predicted_index].lower()
    if "fake" in predicted_label:
        predicted_label = "Fake"
    elif "real" in predicted_label:
        predicted_label = "Real"
    return {
        "label": predicted_label,
        "confidence": max(fake_score, real_score),
        "fake_score": fake_score,
        "real_score": real_score
    }


def aggregate_predictions(results):
    # Check whether predictions exist
    if len(results) == 0:
        raise ValueError("No predictions available!")
    # Count Fake and Real predictions
    fake_count = sum(
        1 for result in results
        if result["label"] == "Fake"
    )
    real_count = sum(
        1 for result in results
        if result["label"] == "Real"
    )
    total_faces=len(results)
    # Calculate average Fake score
    average_fake_score = sum(
        result["fake_score"] for result in results
    ) / total_faces
    # Calculate average Real score
    average_real_score = sum(
        result["real_score"] for result in results
    ) / total_faces
    # Majority voting
    if fake_count > real_count:
        majority_prediction = "Fake"
    elif real_count > fake_count:
        majority_prediction = "Real"
    else:
        majority_prediction = "Inconclusive"
    # Average score prediction
    if average_fake_score > 50:
        average_prediction = "Fake"
    elif average_fake_score < 50:
        average_prediction = "Real"
    else:
        average_prediction = "Inconclusive"
    return {
        "majority_prediction": majority_prediction,
        "average_prediction": average_prediction,
        "fake_count": fake_count,
        "real_count": real_count,
        "total_faces": total_faces,
        "average_fake_score": average_fake_score,
        "average_real_score": average_real_score
    }