"""Offline classifier tests with temporary artifacts and synthetic face crops."""

import hashlib
from importlib.util import find_spec
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.classifier import ArtifactError, FaceClassifier, InferenceError, ModelLoadError
from src.classifier import artifacts, inference, model


def _write_artifacts(directory, model_config, processor_config, weights, monkeypatch):
    specs = []
    for name, data, algorithm in (
        ("config.json", json.dumps(model_config).encode(), "git-blob"),
        ("preprocessor_config.json", json.dumps(processor_config).encode(), "git-blob"),
        ("model.safetensors", weights, "sha256"),
    ):
        if algorithm == "git-blob":
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data)
        else:
            digest = hashlib.sha256(data)
        (directory / name).write_bytes(data)
        specs.append(artifacts.Artifact(name, len(data), algorithm, digest.hexdigest()))
    monkeypatch.setattr(artifacts, "ARTIFACTS", tuple(specs))


@pytest.fixture
def configs():
    model_config = {**model._MODEL_CONFIG, "id2label": {"0": "fake", "1": "real"},
                    "label2id": {"fake": 0, "real": 1}}
    return model_config, dict(model._PROCESSOR_CONFIG)


@pytest.mark.parametrize("filename", ["config.json", "preprocessor_config.json", "model.safetensors"])
@pytest.mark.parametrize("failure", ["missing", "size", "digest"])
def test_artifact_failures(tmp_path, configs, monkeypatch, filename, failure):
    _write_artifacts(tmp_path, *configs, b"never parsed", monkeypatch)
    path = tmp_path / filename
    if failure == "missing":
        path.unlink()
    elif failure == "size":
        path.write_bytes(path.read_bytes() + b"x")
    else:
        path.write_bytes(b"x" + path.read_bytes()[1:])

    parse = Mock(side_effect=AssertionError("Parsed before verifying all files"))
    monkeypatch.setattr(model.json, "loads", parse)
    with pytest.raises(ArtifactError, match=f"(?i){failure}.*{filename}"):
        FaceClassifier(tmp_path)
    parse.assert_not_called()


@pytest.mark.parametrize(
    ("target", "key", "value", "message"),
    [
        (0, "architectures", ["AnotherModel"], "architectures"),
        (0, "image_size", 128, "image_size"),
        (0, "id2label", {"0": "real", "1": "fake"}, "label mapping"),
        (0, "label2id", {"real": 0, "fake": 1}, "label mapping"),
        (0, "label2id", {"real": True, "fake": False}, "label mapping"),
        (1, "image_mean", [0.485, 0.456, 0.406], "image_mean"),
        (1, "resample", 0, "resample"),
    ],
)
def test_invalid_configuration(tmp_path, configs, monkeypatch, target, key, value, message):
    configs[target][key] = value
    _write_artifacts(tmp_path, *configs, b"never parsed", monkeypatch)
    with pytest.raises(ModelLoadError, match=message):
        FaceClassifier(tmp_path)


@pytest.mark.parametrize(
    ("crop", "error", "message"),
    [
        ([], TypeError, "NumPy"),
        (np.zeros((4, 4), np.uint8), ValueError, "three channels"),
        (np.zeros((3, 4, 5), np.uint8), ValueError, "three channels"),
        (np.zeros((4, 4, 4), np.uint8), ValueError, "three channels"),
        (np.zeros((4, 4, 3), np.float32), ValueError, "uint8"),
        (np.zeros((0, 4, 3), np.uint8), ValueError, "positive"),
        (np.zeros((4, 0, 3), np.uint8), ValueError, "positive"),
        (np.zeros((1, inference.MAX_IMAGE_DIMENSION + 1, 3), np.uint8), ValueError, "limits"),
        (np.broadcast_to(np.uint8(0), (8000, 6000, 3)), ValueError, "limits"),
    ],
)
def test_invalid_crop(monkeypatch, crop, error, message):
    processor = Mock()
    monkeypatch.setattr(inference, "load_local_model", Mock(return_value=(Mock(), processor)))
    with pytest.raises(error, match=message):
        FaceClassifier().classify(crop)
    processor.assert_not_called()


@pytest.fixture(scope="module")
def ml():
    missing = [name for name in ("torch", "torchvision", "transformers", "safetensors")
               if find_spec(name) is None]
    if missing:
        pytest.skip(f"Optional ML dependencies absent: {', '.join(missing)}")

    import torch
    from safetensors.torch import save
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor

    return SimpleNamespace(torch=torch, save=save, config=ViTConfig,
                           model=ViTForImageClassification, processor=ViTImageProcessor)


@pytest.fixture
def crop():
    return np.full((3, 5, 3), [255, 128, 0], dtype=np.uint8)


@pytest.fixture
def tiny_checkpoint(ml, configs, monkeypatch):
    model_config, _ = configs
    dimensions = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
    model_config.update(dimensions)
    monkeypatch.setattr(model, "_MODEL_CONFIG", {**model._MODEL_CONFIG, **dimensions})
    with ml.torch.device("cpu"):
        net = ml.model(ml.config.from_dict(model_config))
    monkeypatch.setattr(model, "MODEL_PARAMETERS", sum(value.numel() for value in net.parameters()))
    return net.state_dict()


def test_local_checkpoint_and_forward(tmp_path, configs, tiny_checkpoint, ml, monkeypatch, crop):
    _write_artifacts(tmp_path, *configs, ml.save(tiny_checkpoint), monkeypatch)
    classifier = FaceClassifier(tmp_path)
    assert classifier._model.training is False
    assert all(p.device.type == "cpu" and p.dtype == ml.torch.float32
               for p in classifier._model.parameters())
    for name, value in classifier._model.state_dict().items():
        ml.torch.testing.assert_close(value, tiny_checkpoint[name])
    result = classifier.classify(crop)
    assert 0 <= result.fake_score <= 1
    assert 0 <= result.real_score <= 1
    assert result.fake_score + result.real_score == pytest.approx(1)


@pytest.mark.parametrize("failure", ["key", "shape", "dtype", "format"])
def test_incompatible_checkpoint(tmp_path, configs, tiny_checkpoint, ml, monkeypatch, failure):
    key = "classifier.weight"
    if failure == "key":
        tiny_checkpoint["unexpected"] = tiny_checkpoint.pop(key)
    elif failure == "shape":
        tiny_checkpoint[key] = tiny_checkpoint[key][:1].clone()
    elif failure == "dtype":
        tiny_checkpoint[key] = tiny_checkpoint[key].double()
    data = b"invalid safetensors" if failure == "format" else ml.save(tiny_checkpoint)
    _write_artifacts(tmp_path, *configs, data, monkeypatch)
    message = {
        "key": "Checkpoint keys differ",
        "shape": "shape or dtype: classifier.weight",
        "dtype": "shape or dtype: classifier.weight",
        "format": "Cannot initialize ViT",
    }
    with pytest.raises(ModelLoadError, match=message[failure]):
        FaceClassifier(tmp_path)


def test_rgb_normalization_score_mapping_and_reuse(ml, configs, monkeypatch, crop):
    torch = ml.torch
    processor = ml.processor.from_dict(configs[1])

    def forward(*, pixel_values):
        assert torch.is_inference_mode_enabled()
        expected = torch.tensor([1.0, 128 / 127.5 - 1, -1.0])
        torch.testing.assert_close(pixel_values, expected.view(1, 3, 1, 1).expand(1, 3, 224, 224))
        return SimpleNamespace(logits=torch.tensor([[0.0, math.log(3)]]))

    net = Mock(side_effect=forward)
    load = Mock(return_value=(net, processor))
    monkeypatch.setattr(inference, "load_local_model", load)
    classifier = FaceClassifier()
    for _ in range(2):
        result = classifier.classify(crop)
        assert result.real_score == pytest.approx(0.75)
        assert result.fake_score == pytest.approx(0.25)
    load.assert_called_once_with(artifacts.DEFAULT_ARTIFACT_DIR)
    assert net.call_count == 2


@pytest.mark.parametrize("failure", ["shape", "dtype", "nan", "inf"])
@pytest.mark.parametrize("stage", ["processor", "logits"])
def test_invalid_outputs(ml, monkeypatch, crop, failure, stage):
    torch = ml.torch
    shape = (1, 3, 224, 224) if stage == "processor" else (1, 2)
    if failure == "shape":
        output = torch.zeros(shape[1:])
    elif failure == "dtype":
        output = torch.zeros(shape, dtype=torch.float64)
    else:
        output = torch.full(shape, float(failure))
    pixels = output if stage == "processor" else torch.zeros((1, 3, 224, 224))
    net = Mock(return_value=SimpleNamespace(logits=output))
    processor = Mock(return_value=SimpleNamespace(pixel_values=pixels))
    monkeypatch.setattr(inference, "load_local_model", Mock(return_value=(net, processor)))
    with pytest.raises(InferenceError, match="Processor" if stage == "processor" else "logits"):
        FaceClassifier().classify(crop)
    if stage == "processor":
        net.assert_not_called()


@pytest.mark.parametrize("stage", ["processor", "model"])
def test_runtime_error_propagates(ml, monkeypatch, crop, stage):
    cause = RuntimeError("controlled failure")
    net = Mock()
    processor = Mock(return_value=SimpleNamespace(pixel_values=ml.torch.zeros((1, 3, 224, 224))))
    failing_component = processor if stage == "processor" else net
    failing_component.side_effect = cause
    monkeypatch.setattr(inference, "load_local_model", Mock(return_value=(net, processor)))
    with pytest.raises(InferenceError) as error:
        FaceClassifier().classify(crop)
    assert error.value.__cause__ is cause
