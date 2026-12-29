import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL = "dima806/deepfake_vs_real_image_detection"

# crop margin that worked best for each model in my sweep (see README)
RECOMMENDED_MARGIN = {
    "dima806/deepfake_vs_real_image_detection": 1.5,
}

class DeepfakeClassifier:
    """Wraps a HuggingFace image-classification model that outputs Real / Fake."""

    def __init__(self, model_name=DEFAULT_MODEL):
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = (AutoModelForImageClassification
                      .from_pretrained(model_name).to(self.device).eval())
        self.id2label = self.model.config.id2label
        print("Model labels:", self.id2label)

        # find which output index means "fake" instead of assuming its position
        self.fake_id = next(
            (i for i, name in self.id2label.items() if "fake" in name.lower()), None)
        if self.fake_id is None:
            raise ValueError(f"No 'fake' label found in {self.id2label}")

    def predict(self, face_bgr, threshold=0.5):
        """face_bgr: a cropped face as an OpenCV (BGR) array."""
        rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)          # model expects RGB
        inputs = self.processor(images=Image.fromarray(rgb), return_tensors="pt")
        inputs = inputs.to(self.device)
        with torch.no_grad():
            logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0].cpu()
        fake_prob = probs[self.fake_id].item()
        return {
            "label": "Fake" if fake_prob >= threshold else "Real",
            "fake_prob": fake_prob,
            "probs": {self.id2label[i]: p.item() for i, p in enumerate(probs)},
        }