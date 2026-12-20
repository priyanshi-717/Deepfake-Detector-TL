# Week 3 — Deepfake Detection Evaluation Report

**Contributor:** Gandla Anirudh  25116035
**Project:** Deepfake Detection System  


## 1. Objective

The objective of Week 3 was to extend the existing image-based deepfake detection system to support video analysis, evaluate pretrained classifiers on a labelled dataset, and investigate methods for improving detection performance.

## 2. Methodology

The video detection pipeline consists of:

1. Uniform frame sampling using OpenCV.
2. Face detection and extraction using MediaPipe BlazeFace.
3. Image preprocessing and RGB conversion.
4. Face classification using a pretrained Vision Transformer.
5. Frame-level and video-level score aggregation.
6. Final classification and visualization using Streamlit.

The application supports adjustable frame sampling and three aggregation strategies: Mean, Maximum and Top 3 Average.

## 3. Evaluation Dataset

The Small-scale Deepfake Forgery Video Dataset (SDFVD) was used for experimental evaluation.

| Parameter | Value |
|---|---:|
| Genuine videos | 53 |
| Manipulated videos | 53 |
| Total videos | 106 |
| Samples per video | 10 |
| Targeted frame samples | 1,060 |
| Default decision threshold | 50% |

All 106 videos were processed without processing errors. Four videos produced inconclusive results because no faces were detected in their sampled frames.

## 4. Evaluation Metrics

The system was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Classification coverage

Deepfake was treated as the positive class. Inconclusive predictions were counted as unsuccessful predictions when calculating overall accuracy, and inconclusive fake videos were included as missed detections when calculating recall.

## 5. Pretrained Model Comparison

Two pretrained Vision Transformer classifiers were evaluated under identical sampling, face extraction, mean aggregation and threshold conditions.

| Metric | Model 1 — prithivMLmods ViT | Model 2 — hamzenium ViT |
|---|---:|---:|
| Accuracy | 51.89% | 50.00% |
| Precision | 64.29% | 100.00% |
| Recall | 16.98% | 3.77% |
| F1-score | 26.87% | 7.27% |
| Coverage | 96.23% | 96.23% |

Model 1 was retained because of its comparatively higher accuracy, recall and F1-score.

Although Model 2 achieved 100% precision, it correctly detected only two of the 53 manipulated videos, demonstrating the importance of considering multiple evaluation metrics.

## 6. Full-Frame vs Cropped-Face Classification

A pilot experiment involving ten videos was conducted to investigate whether full-frame classification could improve performance.

| Approach | Accuracy |
|---|---:|
| Cropped-face classification | 50.00% |
| Full-frame classification | 50.00% |

Neither approach demonstrated superior accuracy in this small pilot experiment. Cropped-face classification was retained for subsequent experiments.

## 7. Threshold Analysis

Different classification thresholds ranging from 10% to 60% were evaluated using the baseline model scores.

| Threshold | Accuracy | Recall | F1-score |
|---|---:|---:|---:|
| 10% | 48.11% | 83.02% | 62.41% |
| 20% | 52.83% | 49.06% | 52.00% |
| 30% | 57.55% | 33.96% | 45.57% |
| 35% | 57.55% | 32.08% | 44.16% |
| 50% | 51.89% | 16.98% | 26.87% |
| 60% | 51.89% | 9.43% | 16.95% |

Lower thresholds increased sensitivity to manipulated videos but also increased false positives. Threshold adjustment alone did not establish reliable detection performance.

## 8. Aggregation Strategy Comparison

Three video-level aggregation methods were evaluated using Model 1 at a fixed 50% decision threshold.

| Metric | Mean | Maximum | Top 3 Average |
|---|---:|---:|---:|
| Accuracy | 51.89% | 57.55% | 52.83% |
| Precision | 64.29% | 64.71% | 60.87% |
| Recall | 16.98% | 41.51% | 26.42% |
| F1-score | 26.87% | 50.57% | 36.84% |

Maximum aggregation achieved the highest accuracy, recall and F1-score among the three strategies under these conditions.

## 9. Confusion Matrix — Maximum Aggregation

| Actual / Predicted | Realism | Deepfake | Inconclusive |
|---|---:|---:|---:|
| Realism | 39 | 12 | 2 |
| Deepfake | 29 | 22 | 2 |

Compared with mean aggregation, maximum aggregation correctly detected 13 additional manipulated videos, while producing seven additional false positives.

## 10. Performance Improvement

| Metric | Baseline | Maximum aggregation | Improvement |
|---|---:|---:|---:|
| Accuracy | 51.89% | 57.55% | +5.66 percentage points |
| Recall | 16.98% | 41.51% | +24.53 percentage points |
| F1-score | 26.87% | 50.57% | +23.70 percentage points |

Maximum aggregation was selected as the experimental default in the web application. Mean and Top 3 Average remain available for comparison.

## 11. Evaluation Visualizations

The following visualizations are available in the `evaluation_plots/` directory:

- `confusion_mean.png`
- `confusion_maximum.png`
- `confusion_top_3_average.png`
- `aggregation_comparison.png`
- `model_comparison.png`

## 12. Limitations

- The pretrained classifiers demonstrate limited detection accuracy on SDFVD.
- The evaluation dataset