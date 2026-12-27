import sys
import torch
import torch.nn as nn
from torchvision import models, transforms
from huggingface_hub import hf_hub_download
from PIL import Image

def load_model():
    # download the trained weights (cached after the first run)
    path = hf_hub_download("Xicor9/efficientnet-b0-ffpp-c23",
                           "efficientnet_b0_ffpp_c23.pth")
    # build an empty EfficientNet-B0 with 2 outputs
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    # fill it with the trained weights
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model

# preprocessing: check this against the model card
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

def predict(image, model):
    x = preprocess(image.convert("RGB")).unsqueeze(0)  # add batch dimension
    with torch.no_grad():
        probs = model(x).softmax(dim=1)[0]
    return {"Real": probs[0].item(), "Fake": probs[1].item()}

if __name__ == "__main__":
    print(predict(Image.open(sys.argv[1]), load_model()))