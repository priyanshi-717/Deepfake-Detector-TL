import cv2
import torch
import torch.nn as nn
from pathlib import Path

# Load and preprocess image
image_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.jpg"

image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Could not load the image.")

image = cv2.resize(image, (224, 224))
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

x = torch.from_numpy(image)
x = x.permute(2, 0, 1).float() / 255.0
x = x.unsqueeze(0)

print("Input:", x.shape)

# Define CNN layers
conv1 = nn.Conv2d(
    in_channels=3,
    out_channels=16,
    kernel_size=3,
    stride=1,
    padding=1
)

relu = nn.ReLU()

pool = nn.MaxPool2d(
    kernel_size=2,
    stride=2
)

conv2 = nn.Conv2d(
    in_channels=16,
    out_channels=32,
    kernel_size=3,
    padding=1
)

flatten = nn.Flatten()

fc = nn.Linear(32 * 56 * 56, 2)

# Forward pass
with torch.no_grad():

    x = conv1(x)
    print("After Conv1:", x.shape)

    x = relu(x)
    print("After ReLU:", x.shape)

    x = pool(x)
    print("After Pool1:", x.shape)

    x = conv2(x)
    print("After Conv2:", x.shape)

    x = relu(x)

    x = pool(x)
    print("After Pool2:", x.shape)

    x = flatten(x)
    print("After Flatten:", x.shape)

    x = fc(x)
    print("After Linear:", x.shape)

    probabilities = torch.softmax(x, dim=1)

    print("Raw logits:", x)
    print("Softmax output:", probabilities)
