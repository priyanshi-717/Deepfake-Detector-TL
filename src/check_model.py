import transformers
from transformers import AutoModelForImageClassification

MODEL_DIR = "data/models/vit-deepfake-v1"

print("transformers version:", transformers.__version__)

model, info = AutoModelForImageClassification.from_pretrained(
    MODEL_DIR, output_loading_info=True
)
print("Labels:", model.config.id2label)
print("Missing keys:   ", len(info["missing_keys"]))
print("Unexpected keys:", len(info["unexpected_keys"]))
