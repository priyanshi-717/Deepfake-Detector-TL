# Phase 3B: on-device efficiency benchmark (Model A, EfficientNet-B0)

CPU-only, Windows laptop (16 logical cores), 224x224 face crops, single run per configuration.
Each backend runs in a fresh process. Latency = model forward only (crops pre-converted to float tensors);
face detection is not included. `peak+` = peak working set minus the baseline after loading test crops
(approximate: includes runtime library overhead). Accuracy is measured on 36 evaluation clips; the 12
clips used for INT8 calibration are excluded. Median per-clip aggregation. Versions: see requirements-lock.txt.

## 4 threads

| Backend | Size (MB) | peak+ (MB) | b1 median / p95 (ms) | b16 (ms/frame) | AUC [95% CI] | F1@0.5 | decision flips | Spearman vs FP32 |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 15.58 | 570 | 25.03 / 33.34 | 21.17 | 0.94 [0.85, 1.00] | 0.80 | 0.0% | 1.00 |
| ONNX FP32 | 15.29 | 478 | 7.77 / 10.24 | 10.63 | 0.94 [0.85, 1.00] | 0.80 | 0.0% | 1.00 |
| ONNX INT8 (naive static) | 4.66 | 208 | 6.51 / 8.60 | 4.71 | 0.43 [0.24, 0.64] | 0.00 | 33.6% | 0.10 |

## 1 thread

| Backend | Size (MB) | peak+ (MB) | b1 median / p95 (ms) | b16 (ms/frame) | AUC [95% CI] | F1@0.5 | decision flips | Spearman vs FP32 |
|---|---|---|---|---|---|---|---|---|
| PyTorch FP32 | 15.58 | 559 | 32.62 / 39.39 | 35.51 | 0.94 [0.85, 1.00] | 0.80 | 0.0% | 1.00 |
| ONNX FP32 | 15.29 | 477 | 14.15 / 16.50 | 17.44 | 0.94 [0.85, 1.00] | 0.80 | 0.0% | 1.00 |
| ONNX INT8 (naive static) | 4.66 | 206 | 11.04 / 12.76 | 10.74 | 0.43 [0.24, 0.64] | 0.00 | 33.6% | 0.10 |

## Findings
- ONNX Runtime FP32 reproduces PyTorch exactly (max logit difference 3.8e-5) and is 3.2x (4 threads) / 2.3x
  (1 thread) faster at batch 1, with lower peak memory.
- Naive static INT8 (QDQ, per-channel INT8 weights, UINT8 activations, min-max calibration on 192 crops from 12
  clips, all nodes quantized) is 3.3x smaller and 1.2x-2.3x faster than ONNX FP32, but destroys accuracy
  (AUC 0.43, Spearman 0.10 vs FP32). It is NOT a usable configuration.
- Cause not yet diagnosed. Likely suspects: min-max activation ranges, quantized squeeze-and-excite / SiLU /
  depthwise layers, small calibration set. The next step is an ablation, not a claim.

## Limitations
- Single run, laptop CPU, no thermal control; 4 and 1 threads only.
- 36 evaluation clips from the FF++ dev set (wide CIs); calibration clips excluded from accuracy.
- Latency excludes face detection and preprocessing.
