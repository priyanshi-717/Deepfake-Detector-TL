# Evaluation Notes & Model Comparison

Benchmark runs from `scripts/evaluate_benchmark.py` across two public test subsets:

1. **Synthetic vs. Real Face Portraits (`TheKernel01/140k-Real-and-Fake-Faces`, `test` split):** 100 images (50 real faces, 50 StyleGAN faces) at 256x256 resolution.
2. **Compressed Video Face-Swaps (`dfb-data/deep-fake-detection-cropped`, DFDC subset):** 40 short clips (20 real, 20 manipulated) at 112x112 resolution, sampled at 8 frames per clip with `top_k_mean` temporal aggregation.

Unless noted otherwise, runs used `threshold = 0.50`, `margin = 0.35`, and `backend = auto`.

## 1. Synthetic vs. Real Face Portraits (100 Images)

### Default Two-Backbone Comparison (`reports/faces140k_default2/`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `community_vit` | 0.8400 | 1.0000 | 0.6800 | 0.8095 | 0.9904 | 0 | 16 |
| `siglip_v1` | 0.8300 | 0.9231 | 0.7200 | 0.8090 | 0.9492 | 3 | 14 |
| **2-Model Ensemble** | **0.8800** | **1.0000** | **0.7600** | **0.8636** | **0.9896** | **0** | **12** |

### Four-Model Baseline Comparison (`reports/faces140k/`)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `community_vit` | 0.8400 | 1.0000 | 0.6800 | 0.8095 | 0.9904 | 0 | 16 |
| `siglip_v1` | 0.8300 | 0.9231 | 0.7200 | 0.8090 | 0.9492 | 3 | 14 |
| `vit_v2` | 0.5000 | 0.5000 | 0.3000 | 0.3750 | 0.5384 | 15 | 35 |
| `vit_dima806` | 0.5400 | 0.5286 | 0.7400 | 0.6167 | 0.5448 | 33 | 13 |
| **4-Model Ensemble** | **0.8800** | **0.9524** | **0.8000** | **0.8696** | **0.9488** | **2** | **10** |

Comparing the two tables shows why the app pairs `community_vit` and `siglip_v1` by default instead of averaging all four models equally: adding `vit_v2` and `vit_dima806` lowered ensemble ROC-AUC from `0.9896` to `0.9488` and introduced false positives on real faces.

Saved confusion matrices and ROC curves:
- [reports/faces140k_default2/confusion_matrix_ensemble.png](../reports/faces140k_default2/confusion_matrix_ensemble.png)
- [reports/faces140k_default2/roc_curve_ensemble.png](../reports/faces140k_default2/roc_curve_ensemble.png)
- [reports/faces140k/confusion_matrix_vit_v2.png](../reports/faces140k/confusion_matrix_vit_v2.png)
- [reports/faces140k/confusion_matrix_vit_dima806.png](../reports/faces140k/confusion_matrix_vit_dima806.png)
- [reports/faces140k/roc_curve_community_vit.png](../reports/faces140k/roc_curve_community_vit.png)
- [reports/faces140k/roc_curve_siglip_v1.png](../reports/faces140k/roc_curve_siglip_v1.png)

### Threshold Calibration on `community_vit + siglip_v1`

Although `community_vit` reached `0.9904` ROC-AUC on the 100-image set, its default `0.50` accuracy was `84.0%` (`16` false negatives, `0` false positives) because its sigmoid probabilities stay near `0.00` on real images and spread across `0.05` to `0.99` on generated faces. Sweeping the decision threshold on the 2-model ensemble in `reports/faces140k_default2/benchmark_report.json`:

| Threshold | Accuracy | Precision | Recall | F1 | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- |
| 0.20 | 0.9300 | 0.9057 | 0.9600 | 0.9320 | 5 | 2 |
| 0.30 | 0.9200 | 0.9375 | 0.9000 | 0.9184 | 3 | 5 |
| **0.40** | **0.9400** | **1.0000** | **0.8800** | **0.9362** | **0** | **6** |
| 0.50 | 0.8800 | 1.0000 | 0.7600 | 0.8636 | 0 | 12 |

At `threshold = 0.40`, the 2-model default ensemble reaches `94.0%` accuracy and `0.9362` F1 with `0` false positives.

### Crop Padding Ablation (`margin = 0.20` vs `0.35`, `reports/faces140k_margin020/`)

Tightening `margin` from `0.35` to `0.20` on the same 100 images reduced performance across both models because hairlines, ear boundaries, and surrounding transitions were cropped away:

| Margin | `community_vit` Acc / AUC | `siglip_v1` Acc / AUC | 2-Model Ensemble Acc / F1 / AUC |
| --- | --- | --- | --- |
| `0.20` | 0.6500 / 0.9462 | 0.8100 / 0.9400 | 0.7000 / 0.5714 / 0.9694 |
| `0.35` | 0.8400 / 0.9904 | 0.8300 / 0.9492 | 0.8800 / 0.8636 / 0.9896 |

Saved ablation outputs:
- [reports/faces140k_margin020/benchmark_report.json](../reports/faces140k_margin020/benchmark_report.json)
- [reports/faces140k_margin020/confusion_matrix_ensemble.png](../reports/faces140k_margin020/confusion_matrix_ensemble.png)
- [reports/faces140k_margin020/roc_curve_ensemble.png](../reports/faces140k_margin020/roc_curve_ensemble.png)

## 2. Low-Resolution Compressed DFDC Video Clips (`reports/dfdc_sample/`, 40 Clips)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `community_vit` | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.3950 | 0 | 20 |
| `siglip_v1` | 0.5250 | 1.0000 | 0.0500 | 0.0952 | 0.5925 | 0 | 19 |
| `vit_v2` | 0.3750 | 0.2727 | 0.1500 | 0.1935 | 0.3600 | 8 | 17 |
| `vit_dima806` | 0.4750 | 0.4865 | 0.9000 | 0.6316 | 0.5212 | 19 | 2 |
| **4-Model Ensemble** | **0.5000** | **0.0000** | **0.0000** | **0.0000** | **0.4300** | **0** | **20** |

Saved DFDC plots:
- [reports/dfdc_sample/confusion_matrix_siglip_v1.png](../reports/dfdc_sample/confusion_matrix_siglip_v1.png)
- [reports/dfdc_sample/confusion_matrix_vit_dima806.png](../reports/dfdc_sample/confusion_matrix_vit_dima806.png)
- [reports/dfdc_sample/roc_curve_siglip_v1.png](../reports/dfdc_sample/roc_curve_siglip_v1.png)

### Failure-Mode Analysis on Compressed Video

- **Heavy downscaling and compression:** The DFDC clips are `112x112` H.264-compressed crops. Resizing `112x112` frames up to `384x384` (`community_vit`) or `512x512` (`siglip_v1`) removes high-frequency synthesis traces, leaving both models conservative (`0` false positives, high false negatives).
- **Compression sensitivity in older checkpoints:** `vit_dima806` flags nearly every compressed frame as `Fake` (`19` false positives out of `20` real clips), consistent with concept drift noted on its model card.
- **Takeaway:** Image-trained detectors separate clean synthetic faces well (`94.0%` ensemble accuracy at `threshold = 0.40`), while heavily compressed video face-swaps require task-specific fine-tuning on FaceForensics++ or DFDC compression levels.

## Reproducing the Benchmarks

```bash
python scripts/evaluate_benchmark.py path/to/dataset \
  --models community_vit siglip_v1 \
  --margin 0.35 \
  --backend auto \
  --aggregation top_k_mean \
  --num-frames 8 \
  --output-dir reports/custom_run
```

This writes `benchmark_report.json` (including `threshold_sweep`), confusion matrix PNGs, and ROC curve PNGs. Optional `--weights` accepts space-separated floats matching `--models`.
