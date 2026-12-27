
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

# Select the Hugging Face model
MODEL_NAME = "desireemcv/vit-face-real-vs-fake"

#  Select CPU as our device
device = torch.device("cpu")

#  Load image processor and model
print("Loading model...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

model = AutoModelForImageClassification.from_pretrained(MODEL_NAME)
model.to(device)
model.eval()

print("Model loaded successfully!")

#  Display model labels
print("\nModel labels:", model.config.id2label)

# Load an image
import os

image_path = "test.jpg"

if not os.path.exists(image_path):
    print("Error: Image not found!")
    print("Please place test.jpg in the project folder.")
    exit()

image = Image.open(image_path).convert("RGB")

print("Image loaded successfully!")
print("Image dimensions:", image.size)
# 6. Preprocess image
inputs = processor(images=image, return_tensors="pt")

#  Run inference
with torch.no_grad():
    outputs = model(**inputs)

#  Convert logits into probabilities
probabilities = torch.softmax(outputs.logits, dim=-1)[0]

#  Display results
print("\nPrediction scores:")

for index, score in enumerate(probabilities):
    label = model.config.id2label[index]
    print(f"{label}: {score.item() * 100:.2f}%")

predicted_index = torch.argmax(probabilities).item()
predicted_label = model.config.id2label[predicted_index]

print("\nFinal prediction:", predicted_label)
