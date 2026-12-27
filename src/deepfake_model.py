
import torch
import torch.nn as nn
from torchvision import models


# 1. Select the device
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# 2. Create the EfficientNet-B0 architecture
model = models.efficientnet_b0(weights=None)


# 3. Change the final layer to predict 2 classes
model.classifier[1] = nn.Linear(
    model.classifier[1].in_features, 2
)


# 4. Load pretrained weights
weights_path = "models/efficientnet_b0_ffpp_c23.pth"

state_dict = torch.load(
    weights_path,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)
print("Checkpoint loaded successfully")

print("Number of parameters:", sum(
    p.numel() for p in model.parameters()
))

print("Classifier:", model.classifier)

# 5. Move model to device
model = model.to(device)


# 6. Set model to evaluation mode
model.eval()


print("Model loaded successfully!")
print("Device:", device)
