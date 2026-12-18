"""Offline CPU smoke tests for the optional Week 1 ML environment."""

from importlib.util import find_spec

import numpy as np
import pytest

from src.preprocessing import decode_image


@pytest.fixture(scope="module")
def ml():
    missing = [
        name for name in ("torch", "torchvision", "transformers")
        if find_spec(name) is None
    ]
    if missing:
        pytest.skip(f"Optional ML dependencies absent: {', '.join(missing)}")

    import torch
    import torchvision
    import transformers

    return torch, torchvision, transformers


@pytest.fixture(scope="module")
def rgb_image() -> np.ndarray:
    import cv2

    bgr = np.full((16, 16, 3), (0, 128, 255), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", bgr)
    assert ok
    return decode_image(encoded.tobytes())


@pytest.fixture
def batch(ml, rgb_image):
    torch, _, _ = ml
    chw = torch.from_numpy(rgb_image).permute(2, 0, 1).to(torch.float32).div(255)
    return chw.unsqueeze(0)


def test_ml_imports(ml):
    torch, torchvision, transformers = ml
    assert torch.version.cuda is None
    assert torch.version.hip is None
    assert callable(torchvision.ops.nms)
    assert callable(transformers.ViTConfig)


def test_cpu_tensor_operations(ml):
    torch, _, _ = ml
    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cpu")
    assert values.device.type == "cpu"
    torch.testing.assert_close((values * 2).sum(dim=0), torch.tensor([8.0, 12.0]))


def test_rgb_to_chw_and_nchw(ml, rgb_image, batch):
    torch, _, _ = ml
    assert rgb_image.shape == (16, 16, 3)
    assert rgb_image.dtype == np.uint8
    assert batch.shape == (1, 3, 16, 16)
    assert batch.dtype == torch.float32
    assert batch.device.type == "cpu"
    chw = batch[0]
    assert chw.shape == (3, 16, 16)
    expected = torch.tensor([1.0, 128 / 255, 0.0])[:, None, None].expand_as(chw)
    torch.testing.assert_close(chw, expected)


def test_tiny_cnn_forward(ml, batch):
    torch, _, _ = ml
    nn = torch.nn
    model = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 2),
    ).to("cpu").eval()

    with torch.inference_mode():
        logits = model(batch)

    assert logits.shape == (1, 2)
    assert logits.device.type == "cpu"
    assert not logits.requires_grad
    assert torch.isfinite(logits).all()


def test_tiny_vit_forward(ml, batch):
    torch, _, transformers = ml
    config = transformers.ViTConfig(
        image_size=16,
        patch_size=8,
        num_channels=3,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=2,
    )
    model = transformers.ViTForImageClassification(config).to("cpu").eval()

    with torch.inference_mode():
        logits = model(pixel_values=batch).logits

    assert logits.shape == (1, 2)
    assert logits.device.type == "cpu"
    assert not logits.requires_grad
    assert torch.isfinite(logits).all()
