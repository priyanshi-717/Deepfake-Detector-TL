# Project Findings & Observations Log

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`

This file records week-by-week empirical findings, real-world edge cases, and tuning decisions made while building and testing the Deepfake Detector pipeline.

---

## 📅 Week 1 — MediaPipe Face Extraction (`src/face_extractor.py`)

### 1. Real-World Multi-Face & Profile Edge Case (`IMG-20250106-WA0010.jpg`)
- **Observation:** Testing the initial `blaze_face_short_range.tflite` setup with `min_detection_confidence=0.5` on a 3-person table discussion photo (`960x720`) detected only **1 of 3 faces** (left foreground subject at `conf=0.522`), missing the middle subject (smaller/further back) and right subject (side profile).
- **Root Cause:** `blaze_face_short_range` is tuned for close-range portraits within ~2 meters, and `0.5` confidence filtered out mid-range/angled faces.
- **Change Made:**
  - Updated `min_detection_confidence` default from `0.5` → `0.35` → **`0.40`** based on real-world edge-case testing (`IMG-20250106-WA0010.jpg` side profile at `0.450`, balanced against false positives below `0.38` seen in `.mkv` testing).
  - Switched default model from `blaze_face_short_range.tflite` (2m, `128×128`) to **`blaze_face_full_range.tflite`** (5m, `192×192`, hosted at `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range` on HuggingFace) after MediaPipe's GCS bucket returned `404` for `full_range_sparse`.
  - Kept `min_face_size=20` so mid-range group faces are captured while tiny distant background bystanders continue to be filtered out.

### 2. Background Bystanders & Speed on Video (`001.mp4` & `2026-11-14_17-24-48.mkv`)
- **Observation (`001.mp4`):** On FaceForensics++ `001.mp4` (news reporter in foreground with distant pedestrians at a bus stop), `MediaPipeFaceExtractor` detected the foreground reporter cleanly across **`16 / 16`** sampled frames (`conf=0.87–0.94`, `sharpness=67–103`) and ignored the tiny background pedestrians.
- **Observation (`2026-11-14_17-24-48.mkv`, 60 fps):** High-FPS/high-resolution `.mkv` clips take noticeably longer because of Colab upload time, `_SEQUENTIAL_SCAN_THRESHOLD = 500` scanning all frames sequentially, and full-res RGB conversion. Also saw 2 non-face false positives at `conf=0.36` and `0.37` when threshold was `0.35`, confirming `0.40` is a better floor.
- **Takeaway & Week 3 Plan:** Keep `min_face_size=20` and `min_detection_confidence=0.40` for Week 1. In **Week 3** (Streamlit app), optimize `_SEQUENTIAL_SCAN_THRESHOLD` / frame downscaling and enforce upload size/duration caps for free CPU hosting.

---

## 📅 Week 2 — Image Models, Fine-Tuning & N-Frame Evaluation
- *Findings to be added during Week 2 Colab experiments.*

## 📅 Week 3 — Streamlit App & Visual Explainability
- *Findings to be added during Week 3 UI development.*

## 📅 Week 4 — Deployment & Final Benchmarking
- *Findings to be added during Week 4 deployment.*
