# Phase 3A: degradation stress test (Model A, FF++ dev clips)

Model: EfficientNet-B0 (`Xicor9/efficientnet-b0-ffpp-c23`, `fake_idx=0`, margin 0.05), median aggregation,
BlazeFace with YuNet fallback. 48 clips (24 real, 24 fake), all usable under all 11 conditions.
Threshold-based columns use P(fake) >= 0.5. dAUC is a paired bootstrap (1000 resamples over clips).

| Condition | AUC [95% CI] | dAUC vs clean [95% CI] | TPR@0.5 | FPR@0.5 |
|---|---|---|---|---|
| clean | 0.92 [0.84, 0.98] | - | 67% | 0% |
| jpeg_q70 | 0.92 [0.84, 0.98] | -0.00 [-0.04, +0.03] | 42% | 0% |
| jpeg_q40 | 0.87 [0.76, 0.95] | -0.05 [-0.11, -0.00] | 17% | 0% |
| jpeg_q20 | 0.68 [0.52, 0.83] | -0.25 [-0.39, -0.11] | 0% | 0% |
| blur_s1.5 | 0.60 [0.43, 0.76] | -0.32 [-0.48, -0.16] | 33% | 21% |
| blur_s3 | 0.42 [0.26, 0.60] | -0.50 [-0.68, -0.30] | 38% | 42% |
| lowlight_mild | 0.93 [0.84, 0.99] | +0.01 [-0.07, +0.09] | 83% | 8% |
| lowlight_severe | 0.54 [0.38, 0.70] | -0.38 [-0.56, -0.21] | 12% | 4% |
| h264_crf28 | 0.83 [0.71, 0.93] | -0.09 [-0.17, -0.02] | 33% | 0% |
| h264_crf35 | 0.65 [0.49, 0.81] | -0.27 [-0.44, -0.13] | 12% | 0% |
| whatsapp_like | 0.74 [0.60, 0.87] | -0.18 [-0.29, -0.09] | 21% | 0% |

## Findings
- Compression (JPEG, H.264) mostly makes fakes look real: TPR falls while FPR stays near 0%. AUC can stay
  unchanged (JPEG q70) while TPR@0.5 collapses, i.e. scores shift without the ranking changing.
- Blur causes false accusations: real clips are flagged as fake (FPR 21% at sigma 1.5, 42% at sigma 3).
- Severe low light drives performance to near chance; mild low light is within noise of clean.
- Even on clean clips TPR@0.5 is only 67%: the default threshold is not usable without calibration.

## Limitations
- 48 clips from the same set used to choose label direction, crop margin and aggregator (dev set, not a test set).
- 11 comparisons without multiple-comparison correction; jpeg_q40 and h264_crf28 are borderline.
- FF++ clips are already C23-compressed, so re-encodes are double compression.
- Degradations are synthetic proxies; `whatsapp_like` is only an approximation of a real messaging pipeline.
- Single model (ViT is at chance on clean clips and was not stress-tested).
