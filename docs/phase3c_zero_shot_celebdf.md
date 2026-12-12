# Phase 3C: zero-shot evaluation on Celeb-DF v2

Frozen settings (chosen on the FF++ dev set before any Celeb-DF result existed): Model A with fake_idx=0, crop
margin 0.05, median aggregation, BlazeFace with YuNet fallback. Celeb-DF clips: 100 real (64 Celeb-real, 36
YouTube-real) and 100 fake (Celeb-synthesis) sampled with seed 0 from the official test list (178 real, 340 fake).
All 200 clips usable; YuNet fallback on 2. Nothing from Celeb-DF was used to pick any setting.
The "FF++-dev threshold" is the 95th percentile of real-clip scores on the 24 FF++ dev real clips (about 5% FPR there).

| Model | FF++ dev AUC | Celeb-DF AUC [95% CI] | @0.5 TPR / FPR | @FF++-dev threshold TPR / FPR |
|---|---|---|---|---|
| EfficientNet-B0 (threshold 0.035) | 0.92 [0.83, 0.98] | 0.77 [0.70, 0.83] | 55% / 22% | 91% / 57% |
| ViT-B/16 (threshold 0.744) | 0.45 [0.28, 0.63] | 0.56 [0.48, 0.63] | 44% / 41% | 19% / 11% |

EfficientNet-B0 by source:

| Source | n | mean score | >= 0.5 | >= FF++-dev threshold |
|---|---|---|---|---|
| Celeb-real | 64 | 0.240 | 25% | 59% |
| Celeb-synthesis (fake) | 100 | 0.558 | 55% | 91% |
| YouTube-real | 36 | 0.217 | 17% | 53% |

## Findings
- Model A loses 0.15 AUC zero-shot (0.92 to 0.77) but stays clearly above chance.
- A threshold tuned on FF++ does not transfer: it flags 57% of real Celeb-DF clips as fake. Real Celeb-DF videos
  score higher than real FF++ videos, so thresholds and calibration must be set per domain.
- The ViT checkpoint is at chance on both datasets (Celeb-DF AUC 0.56, CI includes 0.5). Its training data is
  undocumented, so this is a statement about this checkpoint, not about transformer architectures.

## Limitations
- 200 clips sampled from the 518-clip official test list; clips of the same identity appear several times.
- The FF++-dev threshold comes from 24 real clips and is itself noisy.
- Differences between Celeb-real and YouTube-real (16 vs 6 flagged clips) are within noise.
