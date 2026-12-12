import src.envsetup  # noqa: F401  (must be first)
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.config import MODEL_DIR
from src.envsetup import CACHE
from src.models.effnet import EfficientNetB0FFPP

NPZ = CACHE / "bench" / "crops_effnet.npz"


def to_nchw(crops: np.ndarray) -> np.ndarray:
    """uint8 NHWC -> float32 NCHW in [0, 1]. Model A uses no ImageNet normalisation."""
    return np.ascontiguousarray(crops.astype(np.float32).transpose(0, 3, 1, 2) / 255.0)


class CropReader(CalibrationDataReader):
    def __init__(self, x: np.ndarray, name: str):
        self._it, self._name = iter(x), name

    def get_next(self):
        a = next(self._it, None)
        return None if a is None else {self._name: a[None]}


def export_fp32(model, out: Path):
    dummy = torch.zeros(1, 3, 224, 224)
    common = dict(input_names=["input"], output_names=["logits"], opset_version=17)
    try:
        torch.onnx.export(model, dummy, str(out), dynamo=False,
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, **common)
        print("exported with the legacy TorchScript exporter")
    except Exception as e:
        print(f"legacy exporter failed ({type(e).__name__}: {e}); trying the dynamo exporter")
        torch.onnx.export(model, (dummy,), str(out), dynamo=True, external_data=False,
                          dynamic_shapes=({0: "batch"},), **common)
        print("exported with the dynamo exporter")
    onnx.checker.check_model(str(out))


def main():
    d = np.load(NPZ)
    crops, clip_id, is_calib = d["crops"], d["clip_id"], d["is_calib"]
    calib = to_nchw(crops[is_calib[clip_id]])
    print(f"calibration crops: {len(calib)} (from {int(is_calib.sum())} clips)")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fp32, pre, int8 = (MODEL_DIR / n for n in ("effnet_b0_fp32.onnx", "effnet_b0_fp32_pre.onnx", "effnet_b0_int8.onnx"))

    model = EfficientNetB0FFPP(device="cpu").model.eval()
    export_fp32(model, fp32)

    # parity check: PyTorch vs ONNX Runtime FP32 on ~32 crops
    x = to_nchw(crops[:: max(1, len(crops) // 32)][:32])
    with torch.inference_mode():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"input": x})[0]
    print(f"max |logit diff| PyTorch vs ONNX FP32: {float(np.abs(ref - out).max()):.2e}")

    try:
        quant_pre_process(str(fp32), str(pre))
        src = pre
    except Exception as e:
        print(f"quant_pre_process failed ({type(e).__name__}: {e}); quantizing the raw export")
        src = fp32
    quantize_static(str(src), str(int8), CropReader(calib, "input"), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)

    for p in (fp32, int8):
        print(f"{p.name}: {p.stat().st_size / 2**20:.2f} MB")


if __name__ == "__main__":
    main()
