import sys
import torch
from PIL import Image
from transformers import AutoImageProcessor, SiglipForImageClassification

NAME = "prithivMLmods/deepfake-detector-model-v1"

def load_model():
    processor = AutoImageProcessor.from_pretrained(NAME)
    model = SiglipForImageClassification.from_pretrained(NAME).eval()
    return processor, model

def predict(image, loaded):
    processor, model = loaded
    inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=1)[0]
    # order from the model card: 0 = fake, 1 = real
    return {"Real": probs[1].item(), "Fake": probs[0].item()}

if __name__ == "__main__":
    loaded = load_model()
    for path in sys.argv[1:]:
        print(path, predict(Image.open(path), loaded))