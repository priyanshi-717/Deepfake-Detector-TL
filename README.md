# Deepfake Detector

## Week 1 implementation

The local computer vision pipeline loads JPEG/PNG images, samples RGB frames from short MP4/AVI videos, and saves detected face crops. It uses Python 3.11, NumPy, and OpenCV 4.12 with the CPU YuNet 2023mar checkpoint. Face detection scores describe detections.

### Local setup and demonstration

Run these commands from the repository root in PowerShell. Replace the input paths with your local files and choose fresh output directories.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_yunet.py
.\.venv\Scripts\python.exe -m scripts.extract_faces "C:\media\portrait.jpg" demo_outputs/image
.\.venv\Scripts\python.exe -m scripts.extract_faces "C:\media\clip.avi" demo_outputs/video --frames 8 --max-crops 16
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check
```

Local verification on December 16, 2026 returned **87 passing tests** and no broken requirements. Real model checks used a blank image and a public domain NASA portrait. The CLI saved one image crop and sampled three frames from a synthetic video, saving two of three detections under the requested cap. The video timestamps are estimates based on reported FPS. See the [Phase 2 record](docs/phases/PHASE_02.md) for provenance, optional smoke test fixtures, and limits.

For optional Windows ML smoke tests and the reviewed Colab CPU demonstration, see the [local ML setup](docs/WEEK_1_ML_SETUP.md) and [Colab guide](docs/COLAB_WEEK_1.md).

## Local face classification

The [Phase 4 classifier](docs/phases/PHASE_04.md) returns Real/Fake softmax
scores for an individual RGB face crop. It uses the optional ML environment
and the [pinned local ViT artifacts](docs/phases/PHASE_03.md). The Python API
passed bounded CPU integration and received independent acceptance for local CPU inference.
The image web app, video scoring and benchmark evaluation are later milestones.
Follow the [contribution guide](Contributing.md) for submissions.

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```



### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video
