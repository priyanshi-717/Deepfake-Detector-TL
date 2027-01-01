# Deepfake Detector — Independent Project

**Contributor:** Naman Meel  
**Enrollment Number:** 25113090  
**GitHub:** [@namanm-blip](https://github.com/namanm-blip)  
**Working Branch:** `feature/25113090-NamanMeel`

---

## 📖 Project Overview

With the rapid rise of AI-generated faces and deepfake videos, verifying the authenticity of visual media has become increasingly important. This project builds an end-to-end **Deepfake Detection System** capable of analyzing both **images** and **short videos**, automatically detecting and extracting faces, running inference with pre-trained deep learning models, and presenting confidence-scored predictions (**Real** vs. **AI-Manipulated**) through an interactive **Streamlit** web application.

---

## 🧠 Proposed Methodology & Pipeline

### 1. Image & Video Preprocessing + Face Extraction (Week 1)
- **Image Processing:** Load images using OpenCV, handle BGR-to-RGB color conversion, resize/crop images, and understand tensor representations (`C x H x W` / `B x C x H x W`) for deep learning inputs.
- **Video Frame Sampling:** Read video streams with OpenCV and sample frames at configurable intervals (e.g., 1 frame per second or fixed frame step) to avoid redundant computation.
- **Face Detection & Cropping:** Detect faces in images and sampled frames using **MediaPipe** (`FaceDetection` / `FaceLandmarker`), draw bounding boxes, crop face regions with clean margins, and gracefully handle edge cases (no face detected or multiple faces).

### 2. Pre-Trained Deepfake Classifier & Image MVP (Week 2)
- **Transfer Learning / Pre-trained Inference:** Load a suitable pre-trained Vision Transformer (ViT) or CNN deepfake detection model from the **Hugging Face Model Hub** using `transformers` and `torch` (e.g., `dima806/deepfake_vs_real_image_detection` or `prithivMLmods/Deep-Fake-Detector-v2-Model`, finalized after mentor review).
- **Inference Pipeline:** Convert cropped faces to the model's expected preprocessing format, compute raw logits, apply softmax probabilities for **Real** and **Fake** classes, and output both class labels and confidence scores.
- **Streamlit Image Web App (`app.py`):** Build an interactive UI allowing users to upload images, view detected face crops, inspect per-face predictions and confidence scores, and handle invalid inputs or zero-face images cleanly.

### 3. Video Analysis, Evaluation & Model Comparison (Week 3)
- **Video-Level Prediction & Aggregation:** Run frame sampling → face detection → per-frame classification across short videos and aggregate frame-level results into a video-level verdict using strategies such as **mean confidence averaging** and **majority voting**.
- **Model Evaluation:** Evaluate performance on a labeled subset of a public deepfake benchmark (such as **FaceForensics++** or **Celeb-DF**) using **Accuracy, Precision, Recall, F1-score, and Confusion Matrix**, ensuring no data leakage.
- **Model Comparison:** Compare predictions and failure modes across two pre-trained architectures to understand why models agree or disagree (e.g., compression artifacts, lighting, pose, or training distribution bias).

### 4. Polish, Documentation & Deployment (Week 4)
- Refine the Streamlit UI for both image and video workflows, finalize documentation, and deploy the demo (Hugging Face Spaces / Streamlit Cloud).

---

## 🛠️ Proposed Tech Stack

| Component | Tools / Libraries |
| :--- | :--- |
| Language | Python 3.10+ |
| Computer Vision & Video I/O | OpenCV (`opencv-python`), Pillow (`PIL`), NumPy |
| Face Detection | MediaPipe |
| Deep Learning & Inference | PyTorch, Hugging Face `transformers` |
| Web Application | Streamlit |
| Evaluation & Visualization | scikit-learn, Matplotlib / Seaborn |

---

## 📂 Planned Project Structure

```text
Deepfake-Detector-TL/
├── README.md
├── Contributing.md
├── requirements.txt
├── app.py                  # Streamlit web application (Week 2 & Week 3)
├── src/                    # Modular CV, face extraction, inference & evaluation code
├── notebooks/              # Exploratory & learning notebooks (Colab / Jupyter)
├── samples/                # Non-sensitive sample outputs & screenshots
└── evaluation/             # Evaluation scripts, metrics, and error analysis
```

---

## 🚀 Setup Instructions

Clone the fork and switch to the feature branch:

```bash
git clone https://github.com/namanm-blip/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/25113090-NamanMeel
```

Install dependencies (once `requirements.txt` is added in Week 1):

```bash
pip install -r requirements.txt
```

---

## 📅 Progress Tracker

- [x] **Step 0:** Fork repository, set up branch `feature/25113090-NamanMeel`, and submit initial `README.md` PR
- [ ] **Week 1:** Foundations, image/video processing & MediaPipe face extraction pipeline
- [ ] **Week 2:** Pre-trained Hugging Face deepfake classifier & Streamlit image detection MVP
- [ ] **Week 3:** Video deepfake detection, score aggregation, benchmark evaluation & model comparison
- [ ] **Week 4:** UI polish, deployment & demo
