import cv2
import torch
from torchvision.models import resnet18, ResNet18_Weights

IMAGE_PATH = "data/samples/face1.jpg"


def preprocess(image_bgr):
    # turn an openCV BGR image into a [1,3,224,224] normalized tensor.
    h, w = image_bgr.shape[:2]
    side = min(h, w)
    y1 = (h - side) // 2
    x1 = (w - side) // 2
    crop = image_bgr[y1:y1 + side, x1:x1 + side]
    resized = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    t = (t - mean) / std
    return t


# 1. Load the image and preprocess it
img = cv2.imread(IMAGE_PATH)
x = preprocess(img)
print(f"Input tensor shape: {x.shape}")

# 2. Load the pretrained ResNet18 model
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
model.eval()

# 3. Run the model on the input tensor
with torch.no_grad():
    logits = model(x)
print(f"Logits shape: {logits.shape}")

# 4. Logits -> probabilities
probs = logits.softmax(dim=1)
print(f"Probabilities add up to: {probs.sum().item():.4f}")

# 5. Show the top 5 predicted classes
categories = weights.meta["categories"]
top_probs, top_ids = probs[0].topk(5)
print("\nTop 5 predictions:")
for p, i in zip(top_probs, top_ids):
    print(f"{categories[i]:<25} {p.item():.2%}")
