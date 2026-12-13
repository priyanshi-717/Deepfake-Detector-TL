# Weekly Implementation Plan & Progress Log

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`  
> **Target Deadline:** January 10, 2027  
> **Stack:** Python · OpenCV · MediaPipe · PyTorch / HuggingFace · Google Colab · Streamlit

This document tracks the 4-week implementation plan, technical decisions, experiment notes, and milestones so the final submission and documentation remain clear and reproducible.

---

## 📅 Week 1 — Environment Setup & MediaPipe Face Extraction
**Status:** ✅ Completed

### Objectives
- Set up the Google Colab environment (GPU runtime, dependencies: `opencv-python`, `mediapipe`, `torch`, `transformers`, `timm`, etc.) and define `requirements.txt`.
- Understand and implement face detection & cropping from **both photos and videos** using **OpenCV** and **MediaPipe**.
- Handle real-world edge cases cleanly:
  - Multiple faces in a single image or video frame.
  - Frames/images with zero faces detected.
  - Configurable video frame sampling (uniform / blur-filtered frame extraction) and bounding-box margin/padding.

### Deliverables
- [x] Reproducible Colab setup notebook (`notebooks/01_face_extraction_mediapipe.ipynb`)
- [x] Modular face-extraction utility (`src/face_extractor.py`) + unit tests (`tests/test_face_extractor.py`)
- [x] Initial `requirements.txt`, `findings.md`, and `summary_doc_files/week1_codes_summary.docx`

### Notes / Findings
- Switched to MediaPipe Tasks `FaceDetector` using **`blaze_face_full_range.tflite`** (from HuggingFace `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range`, cached outside Git in `~/.cache/deepfake_detector/`) after MediaPipe's GCS `full_range_sparse` URL returned 404.
- Tuned `min_detection_confidence=0.4` and `min_face_size=20` based on real-world testing (`IMG-20250106-WA0010.jpg`, FaceForensics++ `001.mp4`, and 60fps `.mkv`); added `save_frames_dir` / `save_faces_dir` to save extracted frames and cropped faces separately, plus an Image → PyTorch Tensor check in Colab. See `findings.md` for full details and Week 3 video speed optimization plan.

---

## 📅 Week 2 — Image Model Research, Fine-Tuning (If Needed) & N-Frame Video Evaluation
**Status:** ⬜ Planned

### Objectives
- **Research & Select Candidate Image Models:** Identify top pre-trained transfer-learning **image-based** deepfake detectors (e.g., CNN backbones like EfficientNet/Xception and Vision Transformers from HuggingFace/`timm`).
- **Evaluate & Fine-Tune (If Needed):** Benchmark pre-trained models in Google Colab on public image and video-frame datasets (e.g., FaceForensics++ / Celeb-DF / Kaggle Deepfake samples), and fine-tune candidate model(s) where needed to improve accuracy.
- **N-Frames Video Evaluation & Ensemble Check:** Evaluate the image models on videos using the **N-frames method** (comparing frame counts `N` and aggregation strategies such as mean vs. Top-K/percentile), and also check the accuracy of an **ensemble** model using Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
- **Finalize Model:** Choose the best-performing image-based model setup (and N-frames aggregation strategy) for the Streamlit web app within free-tier CPU deployment limits.

### Deliverables
- [ ] Colab training & benchmarking notebook(s) (`notebooks/02_model_training_and_comparison.ipynb`)
- [ ] Saved comparison metrics table & confusion matrices (photos + N-frame videos, for `README.md`)
- [ ] Finalized model weights exported/selected (hosted on HuggingFace Hub; not committed to Git)

### Notes / Findings
- *To be updated with Colab comparison metrics and chosen model.*

---

## 📅 Week 3 — Explainable Streamlit Web Application
**Status:** ⬜ Planned

### Objectives
- Design and build the interactive **Streamlit** application (`app.py`) supporting **Photo** and **Short Video** uploads using the finalized Week 2 image model (and N-frames video aggregation pipeline).
- Implement **visual explainability** features so predictions are transparent rather than black-box:
  - **Grad-CAM / Attention Heatmap overlay** highlighting facial regions driving the Real vs. Fake prediction.
  - **Frequency-domain (FFT) artifact view** on cropped faces.
  - **Frame-by-frame confidence timeline chart** and suspicious-frame preview for short videos.
  - Multi-face bounding boxes with per-face Real/Fake confidence scores.

### Deliverables
- [ ] Modular inference + explainability code (`src/detector.py`, `src/explainability.py`)
- [ ] Polished Streamlit UI (`app.py`) tested end-to-end on diverse photo and video inputs

### Notes / Findings
- *To be updated during UI development.*

---

## 📅 Week 4 — Public Deployment, Documentation & Submission
**Status:** ⬜ Planned

### Objectives
- Deploy the Streamlit application publicly (**HuggingFace Spaces** or **Streamlit Community Cloud**) and verify cold-start, weight downloading, and inference latency on free-tier CPU.
- Finalize `README.md` with architecture diagram/pipeline, installation steps, Colab benchmark comparison results, live app link, and 2-minute demo video.
- Perform final repository hygiene check (no API keys, credentials, datasets, or large weights tracked) and submit the Pull Request from `feature/24117071-SAIVASHISTA` to `priyanshi-717:main`.

### Deliverables
- [ ] Live public Streamlit app URL
- [ ] Finalized `README.md` & `implementation.md`
- [ ] 2-minute demo video
- [ ] Pull Request submitted (not self-merged) + Fork URL & PR URL shared for evaluation
