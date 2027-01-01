# 🛡️ Traceframe — Deepfake Detection (Image & Video Forensic Screening)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://deepfake-detector-dishank.streamlit.app/)

Traceframe is a Streamlit-based deepfake screening application for images and short videos deployed on **Streamlit Community Cloud**. MediaPipe BlazeFace extracts faces from both input types. Image analysis supports a **Platt-calibrated dual-scale three-model ensemble** (`tamarillo-small`, `siglip2`, and polarity-corrected `vit-v2`) alongside two uncalibrated single-model modes. Video screening uses `tamarillo-small` alone with `0.40` crop padding to generate uncalibrated frame-level Fake Scores.

* **Live App:** https://deepfake-detector-dishank.streamlit.app/
* **Demo Video (2 min):** *(Add link once recorded)*
* **Contributor:** Dishank Tongaria (`25115047`)
* **Branch:** `feature/25115047-Dishank-Tongaria`

---

## Interface Preview

### Tab 1 — `Image analysis` (Dual-Scale Ensemble)

| Upload, Verdict & KPI Summary | Input Crops, Disagreement & Specialist Breakdown |
| :---: | :---: |
| ![Tab 1 Overview](assets/tab1_overview.png) | ![Tab 1 Input Crops, Disagreement and Specialist Breakdown](assets/tab1_evidence.png) |

### Tab 2 — `Video · Frame-level screening`

| Video Upload, Preview & Mean/Peak Scores | Fake Score Timeline & CSV Export |
| :---: | :---: |
| ![Tab 2 Video Summary](assets/tab2_summary.png) | ![Tab 2 Fake Score Timeline and CSV Export](assets/tab2_timeline.png) |

**Top 3 Highest-Scoring Frames**

![Tab 2 Top 3 Highest-Scoring Frames](assets/tab2_top_frames.png)

---

## Project Milestones

- [x] **Week 1 — CV & Face Extraction Pipeline:** Modular face detection and padded face cropping for images and uniformly sampled video frames (`src/face_extractor.py`).
- [x] **Week 2 — Pre-Trained Detector MVP:** Multi-model PyTorch / Hugging Face classifier (`src/detector.py`) and interactive Streamlit image dashboard with 3-tier confidence verdicts (`app.py`).
- [x] **Week 3A — Video Screening & 5-Model GPU Benchmark:** Frame-level video suspicion timeline, peak-frame alert logic, Top 3 crops, and CSV export (`src/video_analyzer.py`, `src/video_ui.py`), plus a Colab T4 GPU evaluation across clean and JPEG quality-65 recompression stress-test splits (`results/comparison.csv`).
- [x] **Week 3B — Polarity Audit, Calibration & Dual-Scale Ensemble:** Identified and corrected an empirical label-polarity inversion in `vit-v2`, configured a Platt-calibrated 3-model weighted-logit ensemble from a 5-fold cross-validation experiment (`src/detector_config.py`), and engineered a sequential CPU `ModelPool` (`max_entries=1`) with adaptive crop padding (`0.40` / `0.10`) and a zero-rerun compression disagreement readout.
- [x] **Week 4 — Cloud Hardening, Traceframe Dark UI & Live Deployment:** Resolved Debian Trixie native graphics/GLib dependencies (`packages.txt`), added input/memory guardrails, refined the dark-theme `Traceframe` forensic workbench UI, and deployed live on Streamlit Community Cloud (Python 3.13, CPU).

---

## System Architecture

```text
Input Image (≤ 8 MB, ≤ 12 MP) / Short Video (≤ 25 MiB, ≤ 30 s, ≤ 2,073,600 px/frame)
        │
        ▼
[1] Input Guardrails & Preprocessing (app.py, src/week3b_ui.py, src/video_ui.py)
    └─ File/pixel/duration caps, EXIF orientation normalization, BGR -> RGB
        │
        ▼
[2] Face Extraction and Mode-Specific Inference (MediaPipe BlazeFace, src/face_extractor.py)
    ├─ Image · Calibrated 3-Model Ensemble (dual-scale, IoU ≥ 0.20 crop matching):
    │    ├─ Wide Crop  (padding = 0.40) ──► tamarillo-small   (Modern GenAI + Compression Specialist)
    │    └─ Tight Crop (padding = 0.10) ──► siglip2           (Modern Synthetic Imagery Specialist)
    │                                   ──► vit-v2 corrected  (Face-Swap / Legacy Deepfake Specialist)
    ├─ Image · Single-Model Modes (uncalibrated, bypass ensemble fusion):
    │    ├─ Social-Media Check (Tamarillo Only, padding = 0.40)
    │    └─ Single Model (Custom: 3 production models, padding = 0.00–0.60)
    └─ Video · Frame-level screening (uncalibrated, bypasses ensemble fusion):
         └─ Uniform sampling (4–12 requested frames) ──► tamarillo-small (padding = 0.40)
        │
        ▼
[3] Thread-Safe Sequential ModelPool (src/detector.py — single active detector reference)
    ├─ Serializes predictions, releases previous detector & invokes gc.collect() on checkpoint switch
    ├─ Ensemble image mode only · Weighted Logit Fusion:
    │    0.15 (Tamarillo) + 0.10 (SigLIP2) + 0.75 (ViT-v2 corrected)
    └─ Ensemble image mode only · Platt Calibration:
         slope = 2.0861, intercept = 2.0195 (src/detector_config.py)
        │
        ▼
[4] Traceframe Dark Forensic Dashboard (app.py + src/week3b_ui.py + src/video_ui.py)
    ├─ Tab 1 (Image analysis): Annotated face box, input crops, 3-tier verdict (calibrated for ensemble;
    │                          uncalibrated 35%/65% for single-model modes), specialist bars,
    │                          spread metric & zero-rerun disagreement warning
    └─ Tab 2 (Video · Frame-level screening): Mean/peak scores (≥ 3 scored frames), Altair timeline,
                                              peak alert (≥ 75%), Top 3 crops & CSV export (50% binary label)
```

---

## Production Models, Modes & Calibration Parameters

| Specialist Key | Hugging Face Checkpoint | Ensemble Crop Padding | Ensemble Weight | Role |
| :--- | :--- | :---: | :---: | :--- |
| `tamarillo-small` | `Tamarillo/ai-image-forensics-guard-small` | `0.40` (wide) | `0.15` | Modern GenAI + JPEG recompression specialist; also powers Video Screening & Social-Media Check |
| `siglip2` | `prithivMLmods/Deepfake-Detect-Siglip2` | `0.10` (tight) | `0.10` | High-precision modern AI-vs-real facial synthesis detector |
| `vit-v2` *(corrected)* | `prithivMLmods/Deep-Fake-Detector-v2-Model` | `0.10` (tight) | `0.75` | Traditional face-deepfake / face-swap specialist after `1 - p` polarity correction (`INVERT_VIT_V2 = True`) |

* **Image Modes (`src/week3b_ui.py`):** **Calibrated 3-Model Ensemble**, **Social-Media Check (Tamarillo Only)**, and **Single Model (Custom)**. Custom mode exposes only the three production models, with padding adjustable from `0.00` to `0.60`. Single-model verdicts use uncalibrated `35%` and `65%` thresholds.
* **Calibrated 3-Tier Image Ensemble Thresholds (`src/detector_config.py`):** The ensemble uses full-precision thresholds from `src/detector_config.py` (`low_thresh = 0.07305354710946556`, `high_thresh = 0.763770449480847`). Scores at or below `low_thresh` are classified as **Likely Real**; scores strictly between the thresholds are **Uncertain — Manual Review Recommended**; scores at or above `high_thresh` are classified as **Likely AI-Manipulated / Fake**. The displayed boundaries are approximately **`7.31%`** and **`76.38%`**. The forced binary cutoff of approximately **`0.7313`** (`0.7312994547011095`) is reserved for binary benchmark evaluation, including the JPEG confusion matrix.
* **Disagreement Warning (Zero-Rerun Guard):** Whenever `tamarillo-small ≤ 0.20` and `siglip2 ≥ 0.80`, the UI displays an independent compression-disagreement warning alongside Tamarillo's uncalibrated score from the same run without re-executing inference. This warning can accompany any ensemble verdict, including a confident classification.
* **Video Screening Thresholds (`src/video_analyzer.py`, `src/video_ui.py`, uncalibrated):** At least **three frames with detected faces** are required for assessment. The mean uncalibrated Fake Score across scored frames determines the verdict: a mean `≤ 35%` indicates **Likely Real**, a mean strictly between `35%` and `65%` indicates **Uncertain**, and a mean `≥ 65%` indicates **Likely AI-Manipulated / Fake**. Any peak `≥ 75%` triggers an alert. With sufficient evidence (`≥ 3` scored frames), a mean `≤ 35%` combined with a peak `≥ 75%` overrides the displayed verdict to manual review.

---

## Experimental Findings & Benchmark Results

Sixteen named model and fusion configurations (representing **14 distinct metric profiles**, as `3M selected` duplicates `3M logit` and `2M selected` duplicates `2M logit`) were benchmarked across two distinct deepfake domains—**Modern AI vs. Real** (`modern_ai_vs_real`) and **Face Deepfake** (`face_deepfake`)—under both **Clean** and **JPEG Q65** recompressed conditions (`results/comparison.csv`).

> **Benchmark Provenance & Replay Note:** Five-fold cross-validation was performed during the original calibration experiment. The saved benchmark (`results/benchmark_predictions.csv`) contains 400 distinct sample IDs evaluated under two compression conditions (800 rows; 100 real and 100 fake per split). The reported ensemble metrics below are four-split macro-averages from `results/comparison.csv`. Applying the current fixed calibration parameters (`src/detector_config.py`) and binary cutoff (`0.7313`) directly to the saved specialist predictions produces slightly different results (15 of 24 per-split metrics differ). The current repository provides fitted inference parameters and specialist predictions; independent reproduction of the cross-validation procedure and reconciliation of those differences requires the original calibration script and fold assignments. Runtime dual-scale performance has not been independently validated.

*Rounding convention:* Per-split Recall and FPR are displayed to two decimal places. Other metrics and all four-split macro-averages are displayed to four decimal places using half-up rounding after aggregation. Floating-point serialization artifacts (specifically `ateeqq-ai` clean `modern_ai_vs_real` ROC-AUC, serialized as `0.9595499999999999` vs. tie-aware recomputation `0.959550`) are resolved against the underlying prediction data where available.

### 1. Empirical Label-Polarity Correction in `vit-v2`

On the face-deepfake benchmark, the checkpoint's index-1 score ranked fake examples inversely to the ground-truth labels (`ROC-AUC = 0.0349`, `FPR = 0.94` on clean `face_deepfake`). The application verifies the expected `id2label` mapping and applies `1 - p` (`INVERT_VIT_V2 = True`) exactly once on each inference path. The underlying cause of the reversed score polarity has not been independently established.

| Condition (`face_deepfake`) | Raw `vit-v2` AUC | Corrected `vit-v2` AUC | Raw FPR → Corrected | Raw Macro-F1 → Corrected | Raw Brier → Corrected |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Clean** | `0.0349` | **`0.9652`** | `0.94` → **`0.06`** | `0.0796` → **`0.9200`** | `0.6704` → **`0.0693`** |
| **JPEG Q65** | `0.0270` | **`0.9730`** | `0.95` → **`0.05`** | `0.0648` → **`0.9350`** | `0.6793` → **`0.0644`** |

### 2. Cross-Domain Specialist Comparison (`results/comparison.csv`)

Single detectors exhibit sharp domain specialization: modern GenAI detectors (`tamarillo-small`, `siglip2`, and their 2-model ensemble `2M logit`) score near-perfectly on `modern_ai_vs_real` but collapse on `face_deepfake`, whereas face-deepfake models (`vit-v2 corrected`, `vit-dima`) show the opposite failure mode. Among 16 named configurations (14 distinct metric profiles), **`3M logit`** and **`3M selected`** share the highest four-split mean ROC-AUC (`0.9743`), Macro-F1 (`0.9231`), Fake-F1 (`0.9163`), and Recall (`0.8775`), alongside the lowest mean Brier score (`0.0569`). `tamarillo-small` achieves the lowest mean FPR (`0.0250`, vs. `0.0300` for `3M logit` and `3M weighted_max`), and `3M linear` also maintains ROC-AUC `≥ 0.9324` across all four splits.

`vit-dima` and `ateeqq-ai` remain comparison baselines rather than deployed ensemble members. Although `vit-dima` achieved near-perfect legacy face-deepfake AUC (`1.0000` / `0.9999`), its modern-synthetic recall was only `0.13` under both conditions; `ateeqq-ai` achieved legacy recall of `0.01` and `0.00`. The deployed ensemble is restricted to three specialists, and the incremental benefit of alternative model combinations has not been established through an ablation study.

#### Modern AI vs. Real (`modern_ai_vs_real`)

| Model / Strategy | Clean AUC | Clean Macro-F1 | Clean Recall / FPR | Clean Brier | Q65 AUC | Q65 Macro-F1 | Q65 Recall / FPR | Q65 Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tamarillo-small` | 0.9866 | 0.9550 | 0.95 / 0.04 | 0.0305 | 0.9883 | 0.9700 | 0.94 / 0.00 | 0.0219 |
| `siglip2` | 1.0000 | 0.9900 | 0.98 / 0.00 | 0.0048 | 1.0000 | 0.9850 | 0.97 / 0.00 | 0.0073 |
| `vit-v2 corrected` | 0.7268 | 0.3278 | 0.04 / 0.18 | 0.2728 | 0.6756 | 0.3135 | 0.04 / 0.23 | 0.2892 |
| `vit-dima` *(baseline)* | 0.8612 | 0.4372 | 0.13 / 0.08 | 0.3640 | 0.8404 | 0.4339 | 0.13 / 0.09 | 0.3680 |
| `ateeqq-ai` *(baseline)* | 0.9596 | 0.8948 | 0.94 / 0.15 | 0.0986 | 0.9754 | 0.9450 | 0.94 / 0.05 | 0.0525 |
| `2M logit` *(Tamarillo + SigLIP2)* | 0.9992 | 0.9900 | 0.99 / 0.01 | 0.0379 | 1.0000 | 0.9950 | 0.99 / 0.00 | 0.0290 |
| `3M linear` | 0.9972 | 0.9700 | 0.97 / 0.03 | 0.0419 | 0.9961 | 0.9650 | 0.97 / 0.04 | 0.0498 |
| **`3M logit` (reported benchmark)** | **0.9993** | **0.9900** | **0.99 / 0.01** | **0.0214** | **0.9992** | **0.9800** | **0.99 / 0.03** | **0.0274** |

#### Face Deepfake (`face_deepfake`)

| Model / Strategy | Clean AUC | Clean Macro-F1 | Clean Recall / FPR | Clean Brier | Q65 AUC | Q65 Macro-F1 | Q65 Recall / FPR | Q65 Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tamarillo-small` | 0.4663 | 0.3404 | 0.02 / 0.06 | 0.4882 | 0.4620 | 0.3443 | 0.01 / 0.00 | 0.4845 |
| `siglip2` | 0.5333 | 0.4465 | 0.18 / 0.17 | 0.4610 | 0.5454 | 0.4302 | 0.15 / 0.15 | 0.4759 |
| `vit-v2 corrected` | 0.9652 | 0.9200 | 0.90 / 0.06 | 0.0693 | 0.9730 | 0.9350 | 0.92 / 0.05 | 0.0644 |
| `vit-dima` *(baseline)* | 1.0000 | 0.9950 | 1.00 / 0.01 | 0.0045 | 0.9999 | 0.9900 | 1.00 / 0.02 | 0.0060 |
| `ateeqq-ai` *(baseline)* | 0.3382 | 0.3278 | 0.01 / 0.07 | 0.5275 | 0.3484 | 0.3220 | 0.00 / 0.05 | 0.5224 |
| `2M logit` *(Tamarillo + SigLIP2)* | 0.5040 | 0.3720 | 0.07 / 0.12 | 0.2866 | 0.5269 | 0.3730 | 0.05 / 0.05 | 0.2835 |
| `3M linear` | 0.9324 | 0.8164 | 0.68 / 0.04 | 0.0919 | 0.9584 | 0.8315 | 0.69 / 0.02 | 0.0770 |
| **`3M logit` (reported benchmark)** | **0.9416** | **0.8689** | **0.78 / 0.04** | **0.0951** | **0.9570** | **0.8534** | **0.75 / 0.04** | **0.0838** |

#### Macro-Average Across All 4 Benchmark Splits (`2 Suites × 2 Conditions`)

| Configuration | Mean ROC-AUC | Mean Macro-F1 | Mean Recall | Mean FPR | Mean Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tamarillo-small` | 0.7258 | 0.6524 | 0.4800 | **0.0250** | 0.2563 |
| `siglip2` | 0.7697 | 0.7129 | 0.5700 | 0.0800 | 0.2372 |
| `vit-v2` *(uncorrected)* | 0.1649 | 0.2925 | 0.5250 | 0.8700 | 0.5002 |
| `vit-v2 corrected` | 0.8351 | 0.6241 | 0.4750 | 0.1300 | 0.1739 |
| `vit-dima` *(baseline)* | 0.9254 | 0.7140 | 0.5650 | 0.0500 | 0.1856 |
| `ateeqq-ai` *(baseline)* | 0.6554 | 0.6224 | 0.4725 | 0.0800 | 0.3002 |
| `2M logit` | 0.7575 | 0.6825 | 0.5250 | 0.0450 | 0.1593 |
| `3M linear` | 0.9710 | 0.8957 | 0.8275 | 0.0325 | 0.0651 |
| **`3M logit` (reported benchmark)** | **0.9743** | **0.9231** | **0.8775** | 0.0300 | **0.0569** |

---

## Cloud Engineering, Memory Profile & Guardrails

* **Observed Cloud Memory Usage:** During one author-recorded Streamlit Community Cloud image-ensemble and eight-frame video session (Python 3.13, CPU-only, Debian Trixie), the highest logged process RSS was **`1,433.5 MiB`** (approximately `1.40 GiB` / `1.50 GB`, as `src/detector.py` divides RSS bytes by `1024²`). Logged post-load RSS ranged from `933.7` to `1,075.6 MiB`, and three observed model evictions reduced RSS by approximately `327–354 MiB`. These measurements are sampled observations around model operations; transient peaks, concurrent-session requirements, and available container headroom may differ.
* **Face Selection & Sequential `ModelPool`:** The application scores one primary face per image or sampled frame. Ensemble inference selects the highest-confidence tight crop and matches the corresponding wide crop using bounding-box `IoU ≥ 0.20`. The shared CPU `ModelPool` serializes individual predictions, releases the previous detector reference, and invokes `gc.collect()` before switching checkpoints (garbage collection cannot guarantee immediate physical memory reclamation). Both `ModelPool` and `FaceExtractor` use `st.cache_resource(max_entries=1)`. OpenCV and PyTorch thread limits are configured to `1`, with initialization failures logged.
* **Dependencies & Linux System Packages:** Tested with Python 3.13 on Linux using CPU-only PyTorch (`requirements.txt`). Most direct Python dependencies are version-pinned (`psutil` is unpinned), and OpenCV is installed transitively through MediaPipe. `packages.txt` installs `libgl1`, `libglib2.0-0t64`, `libegl1`, and `libgles2` for OpenCV and MediaPipe native graphics/runtime bindings on Debian Trixie.
* **Input Caps, Caching, Export & Error Handling:**
  * **Image uploads:** Capped at **8 MB** and **12 MP** (validated prior to EXIF orientation transpose).
  * **Video uploads:** Capped at **25 MiB**, **30 seconds** based on container metadata, and **2,073,600 pixels per frame** (`1920 × 1080` pixel budget). Users request **4, 6, 8, 10, or 12** uniformly sampled frames (`8` by default); actual usable frame counts may be lower due to clip length or decoding failures. Temporary-file deletion is attempted in a `finally` block, with cleanup failures logged.
  * **Caching & CSV export:** Session-state signatures combine file hashes with relevant analysis settings so results are reused across ordinary UI reruns, while explicit **Analyze** actions perform fresh inference. CSV downloads use `on_click="ignore"` and export the existing timeline, including blank prediction fields for decoded frames without detected faces. Exported binary labels use a **`50%`** cutoff, while the dashboard uses three-tier screening thresholds.
  * **Error redaction & logging:** `.streamlit/config.toml` sets `maxUploadSize = 25` and `showErrorDetails = "none"`, suppressing detailed browser-visible exceptions. Application-level exception handlers use `logging.exception()` to preserve diagnostic information in server logs while displaying generic user-facing errors.

---

## Known Limitations & Validation Notes

* **Calibration Domain Shift:** Platt calibration (`slope = 2.0861`, `intercept = 2.0195`) was fitted on the benchmark preprocessing pipeline; calibrated probabilities under runtime dual-scale adaptive cropping (`0.40` / `0.10`) have not been independently re-validated on an external holdout dataset.
* **Webcam and Smartphone Processing:** Individual webcam and messaging-app smoke tests demonstrated abstention and false-positive failure modes. These examples are anecdotal and do not establish population-level error rates.
* **Partial / Localized AI Edits:** Manipulations outside the padded face crops are invisible to the classifiers, and localized facial edits may also escape detection. Specialist disagreement is an independent warning that can accompany any ensemble verdict, including a confident classification.
* **Social-Media Check and Video Screening:** `tamarillo-small` achieved `0.02` clean and `0.01` JPEG Q65 recall on the legacy `face_deepfake` image benchmark at the benchmark's binary operating point. Its standalone and video modes therefore require particular caution for traditional face-swaps. Tab 2 evaluates uniformly sampled visual frames only (no audio/lip-sync, unsampled frames, or multi-person identity tracking), and video-level recall and reliability across messaging platforms have not been independently measured.
* **Probabilistic Screening Only:** Outputs are forensic screening signals to assist human review—never standalone proof of authenticity or manipulation.

---

## Local Setup & Verification

*Prerequisite:* **Python 3.13** (headless Linux environments also require the system libraries listed in `packages.txt`).

```bash
git clone [https://github.com/weenaf5027n/Deepfake-Detector-TL.git](https://github.com/weenaf5027n/Deepfake-Detector-TL.git)
cd Deepfake-Detector-TL
git checkout feature/25115047-Dishank-Tongaria
python -m pip install -r requirements.txt
python -m scripts.test_ensemble --self-test
python -m streamlit run app.py
```

### Repository Layout — Key Submission Files

```text
├── app.py                              # Traceframe Streamlit entry point, CPU guards, sidebar & layout
├── requirements.txt                    # Python 3.13 CPU dependencies (most direct deps pinned; OpenCV via MediaPipe)
├── packages.txt                        # Debian Trixie system libs (OpenCV + MediaPipe)
├── .streamlit/config.toml              # Dark forensic theme, 25 MiB upload limit, showErrorDetails = "none"
├── assets/                             # Five Traceframe interface screenshots (PNG)
├── src/
│   ├── face_extractor.py               # MediaPipe BlazeFace extraction & uniform video frame sampling
│   ├── detector.py                     # DeepfakeDetector, thread-safe ModelPool, dual-scale ensemble
│   ├── detector_config.py              # Weights, INVERT_VIT_V2 flag, Platt parameters & 3-tier thresholds
│   ├── video_analyzer.py               # Frame-level scoring, aggregation & peak-alert logic
│   ├── week3b_ui.py                    # Traceframe image analysis UI & specialist breakdown
│   └── video_ui.py                     # Traceframe video screening dashboard, Altair timeline & CSV export
├── scripts/test_ensemble.py            # Offline mock tests for inversion, label mapping and ensemble behavior
└── results/
    ├── comparison.csv                  # 16-configuration evaluation across clean and JPEG Q65 splits
    ├── benchmark_predictions.csv       # Saved specialist scores (400 sample IDs × 2 compression conditions)
    └── benchmark_summary.csv           # Original benchmark summary
```