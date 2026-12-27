# 🕵️ Deepfake Detection (Image & Video Analyzer)

An end-to-end **Deepfake Detection Web App** that detects and crops faces from images and short videos using **OpenCV + MediaPipe**, classifies them as **Real or AI-Manipulated** using pre-trained **HuggingFace Vision Transformer / SigLIP2** models, and presents transparent confidence scores in a **Streamlit** dashboard.

**Contributor:** Dishank Tongaria (`25115047`)  
**Branch:** `feature/25115047-Dishank-Tongaria`

---

## Progress & Roadmap

- [x] **Week 1 — CV & Face Extraction Pipeline:** Modular face detection and padded face cropping for both images and sampled video frames (`src/face_extractor.py`).
- [x] **Week 2 — Pre-Trained Detector MVP:** Multi-model PyTorch/HuggingFace classifier (`src/detector.py`) and interactive Streamlit Image Analyzer with side-by-side model comparison and 3-tier confidence verdicts (`app.py`).
- [ ] **Week 3 — Video Analysis & Colab Benchmarking:** Frame-by-frame video suspicion timeline, Top 3 most suspicious faces, and GPU benchmark evaluation (accuracy, precision, recall, confusion matrix).
- [ ] **Week 4 — Deployment & Demo:** Public deployment on Streamlit Community Cloud and 2-minute walkthrough video.

---

## Architecture (Weeks 1–2)

```text
Input Image / Video
        │
        ▼
[1] OpenCV + Pillow (EXIF orientation fix, BGR -> RGB conversion)
        │
        ▼
[2] MediaPipe Tasks FaceDetector (BlazeFace Short-Range)
    └─ Detects faces & extracts padded crops (default padding: 0.10)
        │
        ▼
[3] Pre-Trained Deepfake Classifiers (PyTorch + HuggingFace)
    ├─ prithivMLmods/Deepfake-Detect-Siglip2  (SigLIP2)
    ├─ prithivMLmods/Deep-Fake-Detector-v2-Model (ViT)
    └─ dima806/deepfake_vs_real_image_detection  (ViT)
        │
        ▼
[4] Streamlit Dashboard (3-Tier Verdict + Side-by-Side Comparison)