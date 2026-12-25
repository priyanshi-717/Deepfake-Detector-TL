

import os
import torch
import cv2

from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)


# Path to our fine-tuned local model
MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "best_deepfake_model"
)

# Use GPU if available, otherwise CPU
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Loading fine-tuned deepfake detection model...")
print("Model path:", MODEL_PATH)
print("Device:", device)

# Load processor and fine-tuned model locally
processor = AutoImageProcessor.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model = AutoModelForImageClassification.from_pretrained(
    MODEL_PATH,
    local_files_only=True
)

model.to(device)
model.eval()

print("Fine-tuned model loaded successfully!")
print("Model labels:", model.config.id2label)


def predict_face(face_crop):
    """
    Classify one cropped face as REAL or FAKE.

    Input:
        face_crop: OpenCV image in BGR format.

    Returns:
        predicted_label: REAL or FAKE
        scores: Scores for both classes.
    """

    if face_crop is None or face_crop.size == 0:
        raise ValueError("Invalid face crop.")

    # Convert OpenCV BGR image to RGB
    face_rgb = cv2.cvtColor(
        face_crop,
        cv2.COLOR_BGR2RGB
    )

    # Convert NumPy image to PIL image
    pil_image = Image.fromarray(face_rgb)

    # Preprocess image for ViT
    inputs = processor(
        images=pil_image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    # Model inference
    with torch.no_grad():
        outputs = model(**inputs)

    # Convert logits into class scores
    probabilities = torch.softmax(
        outputs.logits,
        dim=-1
    )[0]

    scores = {}

    for index, probability in enumerate(probabilities):
        label = model.config.id2label[index].upper()

        scores[label] = round(
            probability.item() * 100,
            2
        )

    predicted_index = torch.argmax(
        probabilities
    ).item()

    predicted_label = (
        model.config.id2label[predicted_index].upper()
    )

    return predicted_label, scores
