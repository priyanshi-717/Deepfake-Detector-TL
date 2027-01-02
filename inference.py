import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

model_name = "buildborderless/CommunityForensics-DeepfakeDet-ViT"

processor = AutoImageProcessor.from_pretrained(model_name)
model = AutoModelForImageClassification.from_pretrained(model_name)

model.eval()


def predict_image(image):

    image = image.convert("RGB")

    inputs = processor(images=image, return_tensors="pt")

    with torch.inference_mode():
        outputs = model(**inputs)

    # Convert single logit into probability
    fake_probability = torch.sigmoid(outputs.logits).item()

    real_probability = 1 - fake_probability

    # Create confidence scores
    scores = {
        "Real": real_probability * 100,
        "Fake": fake_probability * 100
    }

    # Final prediction
    if fake_probability >= 0.5:
        prediction = "Fake"
    else:
        prediction = "Real"

    return prediction, scores