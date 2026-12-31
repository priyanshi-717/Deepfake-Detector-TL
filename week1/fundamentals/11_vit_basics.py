
import cv2
import torch
import torch.nn as nn
from pathlib import Path

torch.manual_seed(42)

# Load image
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

# Configuration
patch_size = 16
embed_dim = 256
num_patches = (224 // patch_size) ** 2

# Patch embedding
patch_embedding = nn.Conv2d(
    in_channels=3,
    out_channels=embed_dim,
    kernel_size=patch_size,
    stride=patch_size
)

# Learnable classification token
cls_token = nn.Parameter(
    torch.zeros(1, 1, embed_dim)
)

# Learnable positional embeddings
pos_embedding = nn.Parameter(
    torch.zeros(1, num_patches + 1, embed_dim)
)

# Transformer encoder block
encoder = nn.TransformerEncoderLayer(
    d_model=embed_dim,
    nhead=8,
    dim_feedforward=512,
    dropout=0.0,
    batch_first=True,
    norm_first=True
)

# Classification head
classifier = nn.Linear(embed_dim, 2)

# Forward pass
with torch.no_grad():

    x = patch_embedding(x)
    print("Patch embeddings:", x.shape)

    x = x.flatten(2)
    print("Flattened:", x.shape)

    x = x.transpose(1, 2)
    print("Patch sequence:", x.shape)

    cls = cls_token.expand(x.size(0), -1, -1)

    x = torch.cat([cls, x], dim=1)
    print("After CLS token:", x.shape)

    x = x + pos_embedding
    print("After position embeddings:", x.shape)

    x = encoder(x)
    print("After Transformer:", x.shape)

    x = x[:, 0, :]
    print("CLS representation:", x.shape)

    logits = classifier(x)
    print("Output logits:", logits.shape)

    probabilities = torch.softmax(logits, dim=1)

    print("Softmax output:", probabilities)
