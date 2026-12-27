import torch
from transformers import ViTForImageClassification, ViTImageProcessor

NAME = "buildborderless/CommunityForensics-DeepfakeDet-ViT"

def load_model():
    processor = ViTImageProcessor.from_pretrained(NAME)
    model = ViTForImageClassification.from_pretrained(NAME).eval()
    return processor, model

def predict(image, loaded):
    processor, model = loaded
    inputs = processor(image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        fake = torch.sigmoid(model(**inputs).logits).item()
    return {"Real": 1 - fake, "Fake": fake}