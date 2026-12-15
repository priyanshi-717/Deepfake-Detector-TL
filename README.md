# Deepfake Detector (Transfer Learning)

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`  
> **Status:** Week 1 Complete (Face Extraction Pipeline) · Weeks 2–4 In Progress

An explainable **Deepfake Detection** pipeline and web application built with **OpenCV**, **MediaPipe**, **PyTorch / HuggingFace**, and **Streamlit**. The project extracts and crops faces from photos and short videos, benchmarks image-based transfer-learning models in **Google Colab**, and deploys an interactive public **Streamlit** app.

---

## 📁 Repository Structure

```text
Deepfake-Detector-TL/
├── src/
│   ├── __init__.py                         # Public package exports
│   └── face_extractor.py                   # MediaPipe Tasks FaceDetector pipeline (photos & videos)
├── tests/
│   └── test_face_extractor.py              # Automated pytest suite (14 functions, 21 cases)
├── notebooks/
│   └── 01_face_extraction_mediapipe.ipynb  # Week 1 Google Colab notebook (setup, tests, demos)
├── samples_week1_chcek/                    # Sample test photos/videos (& Colab saved outputs/)
├── summary_doc_files/
│   └── week1_codes_summary.docx            # Detailed Week 1 code & library walkthrough
├── requirements.txt                        # Project dependencies
├── implementation.md                       # 4-week implementation plan & progress log
├── findings.md                             # Week-by-week empirical findings & tuning notes
├── Contributing.md                         # Contribution workflow & PR guidelines
└── README.md                               # Project documentation & run instructions
```

---

## 🚀 How to Run (Week 1 — Face Extraction Pipeline)

### Option 1: Google Colab (Recommended)
1. Open the Week 1 notebook directly in Colab:  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saivashista-23/Deepfake-Detector-TL/blob/feature/24117071-SAIVASHISTA/notebooks/01_face_extraction_mediapipe.ipynb)
2. Run **Runtime → Run all**:
   - **Cell 1:** Clones/pulls `saivashista-23/Deepfake-Detector-TL` (`feature/24117071-SAIVASHISTA`) and installs `requirements.txt`.
   - **Cell 2:** Runs `tests/test_face_extractor.py` across 4 groups (`Geometry & Clamping`, `Config & Model Cache`, `Zero-Face & Error Handling`, `End-to-End Photo & Video`).
   - **Cell 3:** Runs photo face extraction on `samples_week1_chcek/` (or uploaded/public portraits + zero-face test) and verifies **Image → PyTorch Tensor** conversion `(3, 224, 224)`.
   - **Cell 4:** Runs video frame sampling (`num_frames=16`), saves extracted frames and cropped faces under `samples_week1_chcek/outputs/<video_name>/`, and plots cropped face grids.

### Option 2: Local Python Environment
```bash
git clone -b feature/24117071-SAIVASHISTA https://github.com/saivashista-23/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
pip install -r requirements.txt
pytest -v tests/test_face_extractor.py
```

#### Quick Python Usage (`src/face_extractor.py`)
```python
from src.face_extractor import MediaPipeFaceExtractor

with MediaPipeFaceExtractor() as extractor:
    # Photo extraction -> list[ExtractedFace]
    faces = extractor.extract_from_image("photo.jpg")

    # Video extraction -> dict (with optional saving of frames & face crops)
    result = extractor.extract_from_video(
        "clip.mp4",
        num_frames=16,
        max_faces_per_frame=3,
        save_frames_dir="outputs/frames",
        save_faces_dir="outputs/faces",
    )
```

---

## 🛠️ Week 1 Implementation & Libraries

- **`mediapipe (>= 0.10.14)`:** Uses the active MediaPipe Tasks `FaceDetector` (`RunningMode.IMAGE`) with `blaze_face_full_range.tflite` (~1.1 MB, `192×192` internal input, ~5m range) lazily cached in `~/.cache/deepfake_detector/` outside Git.
- **`opencv-python-headless (>= 4.9.0)`:** Image/video decoding, BGR↔RGB conversion, uniform frame sampling, Laplacian sharpness scoring, and resizing (`224×224`).
- **`numpy (>= 1.26.0)` & `pillow (>= 10.0.0)`:** Array validation, uniform frame index spacing, and image display.
- **`pytest (>= 8.0.0)`:** Automated regression suite covering box clamping, cache reuse, zero-face/corrupt inputs, and end-to-end photo/video saving.

---

## 📅 4-Week Roadmap

- [x] **Week 1 — Colab Setup & MediaPipe Face Extraction:** `src/face_extractor.py`, `tests/test_face_extractor.py`, `notebooks/01_face_extraction_mediapipe.ipynb`, `findings.md`.
- [ ] **Week 2 — Image Model Research, Fine-Tuning & N-Frame Video Evaluation:** Compare pre-trained CNN/ViT deepfake detectors (fine-tuning if needed), test ensemble accuracy, and evaluate N-frames video accuracy in Colab.
- [ ] **Week 3 — Explainable Streamlit Web App:** Build `app.py` with Grad-CAM/attention heatmaps, FFT frequency view, video frame-by-frame confidence timeline, and video-speed optimization.
- [ ] **Week 4 — Public Deployment & Final Submission:** Deploy publicly (HuggingFace Spaces / Streamlit Community Cloud), finalize benchmarks & 2-minute demo video, and submit PR to `priyanshi-717:main`.
