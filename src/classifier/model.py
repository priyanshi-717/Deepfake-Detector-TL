"""Initialize the pinned ViT using verified bytes and built-in local APIs."""

import json
from pathlib import Path
from typing import TYPE_CHECKING

from .artifacts import FAKE_INDEX, IMAGE_SIZE, MODEL_PARAMETERS, REAL_INDEX, read_verified_artifacts
from .errors import ModelLoadError

if TYPE_CHECKING:
    from transformers import ViTForImageClassification, ViTImageProcessor

_MODEL_CONFIG = {
    "model_type": "vit",
    "architectures": ["ViTForImageClassification"],
    "dtype": "float32",
    "image_size": IMAGE_SIZE,
    "patch_size": 16,
    "num_channels": 3,
    "hidden_size": 768,
    "intermediate_size": 3072,
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "hidden_act": "gelu",
    "qkv_bias": True,
    "problem_type": "single_label_classification",
}
_PROCESSOR_CONFIG = {
    "image_processor_type": "ViTImageProcessor",
    "size": {"height": IMAGE_SIZE, "width": IMAGE_SIZE},
    "resample": 2,  # Pillow bilinear
    "do_resize": True,
    "do_rescale": True,
    "do_normalize": True,
    "do_convert_rgb": None,
    "rescale_factor": 1 / 255,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def load_local_model(directory: Path) -> tuple["ViTForImageClassification", "ViTImageProcessor"]:
    artifacts = read_verified_artifacts(directory)
    try:
        model_data = json.loads(artifacts["config.json"])
        processor_data = json.loads(artifacts["preprocessor_config.json"])
        for data, expected, name in (
            (model_data, _MODEL_CONFIG, "ViT"),
            (processor_data, _PROCESSOR_CONFIG, "image processor"),
        ):
            if not isinstance(data, dict):
                raise ModelLoadError(f"Invalid {name} configuration object")
            for key, value in expected.items():
                if key not in data or type(data[key]) is not type(value) or data[key] != value:
                    raise ModelLoadError(f"Unexpected {name} configuration for {key}")
        labels = {FAKE_INDEX: "fake", REAL_INDEX: "real"}
        expected_ids = {"fake": FAKE_INDEX, "real": REAL_INDEX}
        label_ids = model_data.get("label2id")
        if (
            model_data.get("id2label") != {str(index): label for index, label in labels.items()}
            or label_ids != expected_ids
            or any(type(index) is not int for index in label_ids.values())
        ):
            raise ModelLoadError("Unexpected ViT label mapping")
    except (ValueError, UnicodeError) as exc:
        raise ModelLoadError("Cannot parse verified ViT configuration JSON") from exc

    try:
        import torch
        from safetensors.torch import load
        from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    except Exception as exc:
        raise ModelLoadError("Cannot import the optional ML runtime from requirements-ml.txt") from exc

    try:
        config = ViTConfig.from_dict(model_data)
        if config.num_labels != 2 or config.id2label != labels or config.label2id != expected_ids:
            raise ModelLoadError("Unexpected label mapping after ViT configuration initialization")
        processor = ViTImageProcessor.from_dict(processor_data)
        state = load(artifacts.pop("model.safetensors"))
        with torch.device("cpu"):
            model = ViTForImageClassification(config).to(device="cpu", dtype=torch.float32)
        if sum(parameter.numel() for parameter in model.parameters()) != MODEL_PARAMETERS:
            raise ModelLoadError("Unexpected ViT parameter count")
        expected = model.state_dict()
        if state.keys() != expected.keys():
            missing = sorted(expected.keys() - state.keys())
            unexpected = sorted(state.keys() - expected.keys())
            raise ModelLoadError(f"Checkpoint keys differ: missing={missing}, unexpected={unexpected}")
        for name, tensor in state.items():
            if tensor.shape != expected[name].shape or tensor.dtype != expected[name].dtype:
                raise ModelLoadError(f"Checkpoint tensor has incompatible shape or dtype: {name}")
        model.load_state_dict(state, strict=True)
        return model.eval(), processor
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError("Cannot initialize ViT from the verified local checkpoint") from exc
