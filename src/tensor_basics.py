"""Week 1 learning script: how an image becomes a tensor and how a CNN classifies it.

Run:  python -m src.tensor_basics --image samples/test.jpg
"""
import argparse

import numpy as np
import torch
from PIL import Image
from torchvision import models


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="path to any image")
    args = parser.parse_args()

    # 1. An image is just a grid of numbers: height x width x 3 colour channels (0-255).
    img = Image.open(args.image).convert("RGB")
    arr = np.array(img)
    print("Numpy array shape (H, W, C):", arr.shape, "| min/max:", arr.min(), arr.max())

    # 2. Models want a tensor: channels first, resized, scaled to 0-1, then normalised.
    weights = models.ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    tensor = preprocess(img).unsqueeze(0)  # add a batch dimension
    print("Tensor shape (batch, C, H, W):", tuple(tensor.shape))

    # 3. A pretrained CNN (ResNet-18) turns the tensor into scores for 1000 classes.
    model = models.resnet18(weights=weights).eval()
    with torch.no_grad():
        logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0]

    # 4. Softmax converts scores to probabilities. Show the top 3.
    top = torch.topk(probs, 3)
    for p, idx in zip(top.values, top.indices):
        print(f"{weights.meta['categories'][idx]}: {p.item():.1%}")

    # A deepfake detector works the same way, but its output has 2 classes: Real / Fake.
    # Vision Transformers (ViT) also take image tensors, but split them into patches
    # and use attention instead of convolutions.


if __name__ == "__main__":
    main()
