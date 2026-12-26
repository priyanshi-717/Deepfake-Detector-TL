# Evaluation Notes & Model Comparison

This document records benchmark measurements collected using `scripts/evaluate_benchmark.py` across two contrasting public test subsets:

1. **Synthetic vs. Real Face Portraits (`TheKernel01/140k-Real-and-Fake-Faces`, `test` split)** — 40 images (20 real faces, 20 StyleGAN-generated faces) at 256x256 resolution.
2. **Compressed Video Face-Swaps (`dfb-data/deep-fake-detection-cropped`, DFDC subset)** — 20 short clips (10 real, 10 manipulated) at 112x112 resolution, sampled at 8 frames per clip with `top_k_mean` temporal aggregation.

All runs used `threshold = 0.50` and `margin_ratio = 0.35`.

## 1. Synthetic vs. Real Face Portraits (40 Images)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `community_vit` | 0.8250 | 1.0000 | 0.6500 | 0.7879 | 0.9900 | 0 | 7 |
| `siglip_v1` | 0.9250 | 0.9474 | 0.9000 | 0.9231 | 0.9750 | 1 | 2 |
| `vit_dima806` | 0.5750 | 0.5517 | 0.8000 | 0.6531 | 0.6200 | 13 | 4 |
| **3-Model Ensemble** | **0.9500** | **1.0000** | **0.9000** | **0.9474** | **0.9700** | **0** | **2** |

Generated confusion matrices are saved in `reports/faces140k/`:
- [reports/faces140k/confusion_matrix_ensemble.png](../reports/faces140k/confusion_matrix_ensemble.png)
- [reports/faces140k/confusion_matrix_siglip_v1.png](../reports/faces140k/confusion_matrix_siglip_v1.png)
- [reports/faces140k/confusion_matrix_community_vit.png](../reports/faces140k/confusion_matrix_community_vit.png)
- [reports/faces140k/confusion_matrix_vit_dima806.png](../reports/faces140k/confusion_matrix_vit_dima806.png)

### Key Observations on Cropping Margin

During testing on the same 40 images, tightening `margin_ratio` from `0.35` down to `0.20` dropped `community_vit` accuracy from `82.5%` to `70.0%` and `siglip_v1` accuracy from `92.5%` to `87.5%`. Tight crops slice away hairlines, ears, and background transitions where generator blending artifacts frequently appear. Setting the default padding to `0.35` keeps that surrounding context intact.

## 2. Low-Resolution Compressed DFDC Video Clips (20 Clips)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | False Positives | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `community_vit` | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.3400 | 0 | 10 |
| `siglip_v1` | 0.5500 | 1.0000 | 0.1000 | 0.1818 | 0.6300 | 0 | 9 |
| `vit_dima806` | 0.4500 | 0.4737 | 0.9000 | 0.6207 | 0.5700 | 10 | 1 |
| **Ensemble** | **0.5000** | **0.0000** | **0.0000** | **0.0000** | **0.5800** | **0** | **10** |

### Why Video Face-Swap Scores Differ

1. **Resolution and compression loss:** The DFDC cropped clips are `112x112` H.264-compressed videos. Upscaling `112x112` frames to `384x384` or `512x512` removes the fine texture cues that `community_vit` and `siglip_v1` rely on, causing conservative predictions (0 false positives, high false negatives).
2. **Domain drift across older ViT checkpoints:** `vit_dima806` predicts `Fake` on nearly every compressed video frame (90% recall, 100% false-positive rate on the 10 real clips), matching the model author's own note regarding distribution drift under compression.
3. **Practical implication:** Off-the-shelf image detectors work well on uncorrupted synthetic faces (`95.0%` ensemble accuracy above), whereas heavily compressed video face-swaps require task-specific fine-tuning on FaceForensics++ / DFDC crops or temporal video models.

## Reproducing the Benchmark

Prepare a directory with `real/` and `fake/` subfolders (images or videos) and run:

```bash
python scripts/evaluate_benchmark.py path/to/dataset \
  --models community_vit siglip_v1 vit_dima806 \
  --output-dir reports/custom_run
```
