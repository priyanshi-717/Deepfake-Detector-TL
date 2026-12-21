import torch
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
def load_model():

    print("Loading image processor...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_ID
    )

    print("Loading deepfake detection model...")

    model = AutoModelForImageClassification.from_pretrained(
        MODEL_ID,
        use_safetensors=True
    )

    model = model.to(DEVICE)
    model.eval()

    return processor, model


if __name__ == "__main__":

    processor, model = load_model()

    print("\n----- MODEL INFORMATION -----")

    print("Model ID:", MODEL_ID)
    print("Device:", DEVICE)
    print("Architecture:", model.config.model_type)
    print("Image size:", model.config.image_size)
    print("Patch size:", model.config.patch_size)
    print("Hidden size:", model.config.hidden_size)
    print("Encoder layers:", model.config.num_hidden_layers)
    print("Attention heads:", model.config.num_attention_heads)
    print("Number of classes:", model.config.num_labels)
    print("Class labels:", model.config.id2label)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Total parameters: {total_params:,}")

    print("\nModel loaded successfully!")
