"""Pre-trained deepfake classifier (Hugging Face Transformers + PyTorch).

Inference steps:
  1. Preprocess: resize to 224x224, scale to [0,1], normalise (done by the model's own processor)
  2. Forward pass -> logits (raw, unbounded scores, one per class)
  3. Softmax -> probabilities that sum to 1 (these are the confidence scores)
"""
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

DEFAULT_MODEL = "dima806/deepfake_vs_real_image_detection"


def _normalise_label(label):
    """Map a model's label name to 'Real' or 'Fake' (handles Real/Fake, Realism/Deepfake)."""
    low = label.lower()
    if "real" in low:
        return "Real"
    if "fake" in low:
        return "Fake"
    raise ValueError(f"Cannot map label '{label}' to Real/Fake. Check the model card.")


class DeepfakeClassifier:
    def __init__(self, model_id=DEFAULT_MODEL):
        self.model_id = model_id
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.eval()  # inference mode (turns off dropout etc.)
        self.id2label = self.model.config.id2label
        self.label_map = {i: _normalise_label(name) for i, name in self.id2label.items()}

    def predict(self, pil_image):
        """Classify one PIL image. Returns dict with Real/Fake probabilities and raw logits."""
        inputs = self.processor(images=pil_image.convert("RGB"), return_tensors="pt")
        with torch.no_grad():  # no gradients needed for inference
            logits = self.model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1)

        scores = {"Real": 0.0, "Fake": 0.0}
        logit_values = {}
        for i in range(len(probs)):
            name = self.label_map[i]
            scores[name] = float(probs[i])
            logit_values[name] = float(logits[i])

        return {
            "real": scores["Real"],
            "fake": scores["Fake"],
            "logits": logit_values,
            "label": "Fake" if scores["Fake"] > scores["Real"] else "Real",
        }
