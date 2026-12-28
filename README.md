# 🕵️ Deepfake Detection (Image & Video Analyzer)

An end-to-end **Deepfake Detection Web App** that extracts faces from images and short videos using **OpenCV + MediaPipe**, classifies them using a **Calibrated Dual-Scale 3-Model Specialist Ensemble** (`tamarillo-small`, `siglip2`, and label-corrected `vit-v2`), and delivers transparent 3-tier confidence verdicts in a **Streamlit** dashboard.

**Contributor:** Dishank Tongaria (`25115047`)  
**Branch:** `feature/25115047-Dishank-Tongaria`

---

## Progress & Roadmap

- [x] **Week 1 — CV & Face Extraction Pipeline:** Modular face detection and padded face cropping for both images and sampled video frames (`src/face_extractor.py`).
- [x] **Week 2 — Pre-Trained Detector MVP:** Multi-model PyTorch/HuggingFace classifier (`src/detector.py`) and interactive Streamlit Image Analyzer with 3-tier confidence verdicts (`app.py`).
- [x] **Week 3A — Video Analyzer & 5-Model GPU Stress Test:** Frame-by-frame video suspicion timeline and Top 3 suspicious faces (`src/video_analyzer.py`, `src/video_ui.py`), plus a Google Colab T4 GPU benchmark across clean and WhatsApp-style JPEG Q65 recompressed splits (`results/benchmark_summary.csv`, `results/benchmark_predictions.csv`).
- [x] **Week 3B — Calibration, Bug Audit & Dual-Scale Ensemble:** Identified and corrected an upstream HuggingFace `config.json` label-inversion bug in `vit-v2`, fitted a 5-fold cross-validated **Platt-calibrated 3-model logit ensemble** (`src/detector_config.py`), and deployed a RAM-safe sequential `ModelPool` with adaptive padding and a **WhatsApp / Social-Media Guard** preset (`src/detector.py`, `src/week3b_ui.py`).
- [ ] **Week 4 — Deployment & Demo:** Public deployment on Streamlit Community Cloud and 2-minute walkthrough video.

---

## Architecture (Week 3B — Calibrated Dual-Scale Ensemble)

```text
Input Image / Video
        │
        ▼
[1] OpenCV + Pillow (EXIF orientation fix, BGR -> RGB conversion)
        │
        ▼
[2] MediaPipe Tasks FaceDetector (BlazeFace Short-Range)
    ├─ Wide Crop  (padding = 0.40) ──► tamarillo-small   (GenAI + Recompression Specialist)
    └─ Tight Crop (padding = 0.10) ──► siglip2           (Modern AI / Face-Swap Specialist)
                                   ──► vit-v2 corrected  (Legacy GAN Deepfake Specialist)
        │
        ▼
[3] RAM-Safe Sequential ModelPool (max 1 model resident in RAM)
    └─ Weighted Logit Fusion (0.15 / 0.10 / 0.75) + Platt Calibration (src/detector_config.py)
        │
        ▼
[4] Streamlit Dashboard (app.py + src/week3b_ui.py + src/video_ui.py)
    ├─ Tab 1 (Image): 3-Tier Calibrated Verdict + Specialist Breakdown + Compression Disagreement Alert
    └─ Tab 2 (Video): Temporal Averaging + Suspicion Timeline + Peak Frame Alerts (tamarillo @ 0.40)