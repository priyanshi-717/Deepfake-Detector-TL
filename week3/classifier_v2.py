import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

MODEL_NAME = "hamzenium/ViT-Deepfake-Classifier"

print("Loading image processor...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

print("Loading classification model...")

model = AutoModelForImageClassification.from_pretrained(
    MODEL_NAME,
    use_safetensors=True
)

model.eval()

print("Alternative classifier ready!")

print("Class labels:", model.config.id2label)
print("Model type:", model.config.model_type)
def classify_face_v2(image):

    image = image.convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    with torch.inference_mode():

        outputs = model(**inputs)

        logits = outputs.logits

        probabilities = torch.softmax(logits, dim=-1)[0]

    scores = {
        "Realism": probabilities[0].item() * 100,
        "Deepfake": probabilities[1].item() * 100
    }

    label = max(scores, key=scores.get)

    confidence = scores[label]

    return label, confidence, scores
if __name__ == "__main__":

    import cv2

    from PIL import Image
    from face_detector import create_detector, extract_faces

    frame = cv2.imread("first_frame.jpg")

    if frame is None:
        raise ValueError("Unable to open test image")

    with create_detector() as detector:
        faces = extract_faces(frame, detector)

    if not faces:
        print("No face detected")

    for i, face in enumerate(faces):

        face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(face_rgb)

        label, confidence, scores = classify_face_v2(image)

        print(f"\nFace {i + 1}")
        print("Prediction:", label)
        print(f"Confidence: {confidence:.2f}%")
        print("Scores:", scores)