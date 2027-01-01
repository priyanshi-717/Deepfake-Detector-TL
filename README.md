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

## Local image detection app

The Streamlit app accepts a JPEG or PNG up to 4 MiB, 2,048 pixels per side
and 2 megapixels. OpenCV decodes the image to RGB, YuNet detects up to
10 faces, and the pinned CPU ViT scores each crop through the reusable
image pipeline. The app displays the original image, crops and per-face
Real/Fake scores. Equal scores display a tie. A no-face result skips inference.

### Windows x64 setup

From the repository root in PowerShell, use CPython 3.11 and the
project-local environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open `http://127.0.0.1:8501` locally. Before choosing **Analyze Image**,
provision the pinned YuNet ONNX file at
`models/yunet/face_detection_yunet_2023mar.onnx` and the three ViT files
under `.development/batch_3_3/artifacts/`. See the [local setup guide](docs/LOCAL_IMAGE_APP.md)
and [artifact manifest details](docs/phases/PHASE_04.md). The app loads
local artifacts on demand and performs inference on CPU. The selected Hugging Face model is `shunda012/vit-deepfake-detector`, pinned to revision `2e4603843cfc4f3458cfe3f672cdb22869c89a3e`.

### Actual application demonstration

![Real-model output for one face in the NASA astronaut portrait](docs/images/phase_05/actual-astronaut.png)

NASA public-domain astronaut portrait. The pinned model displayed Real
0.9839 and Fake 0.0161 for the detected crop. The
[Phase 5 record](docs/phases/PHASE_05.md) includes the two-face and no-face
screenshots and records all three controlled cases.

These cases passed local verification. No genuinely deepfake face was
evaluated. The scores are uncalibrated and cannot establish authenticity.
Training normalization, mentor model approval and
deployment licensing remain unresolved. Follow the [contribution guide](Contributing.md)
for submissions.

## Local video detection API

The Python pipeline scores sampled faces in local MP4 and AVI clips up to
50 MiB and 60 seconds of reported duration. It samples up to 32 frames
(16 by default) and allows up to 10 faces per frame. It averages the paired
Real/Fake scores from each classified frame's highest-Fake face and reports
detection coverage and the peak Fake score with frame index and timestamp.
Clips with no classified faces return no prediction.

The controlled Windows CPU run processed four generated portrait and blank
clips with six classifier calls. Median per-crop inference was 277.603 ms.
The four clips were controlled fixtures. Video Streamlit integration
remains deferred. [Phase 6 usage, limits and results](docs/phases/PHASE_06.md).

### Week 3 video benchmark

The independently accepted local DF26 run (12 genuine and 12 matched AI-generated videos) produced 50% accuracy, precision, recall and F1 with 100% coverage. The confusion matrix was `[[6, 6], [6, 6]]` with true labels as rows and predictions as columns, both ordered Real then Fake. Median pipeline time was 2.869 s per video. See the [Phase 7 results and limitations](docs/phases/PHASE_07.md#actual-df26-benchmark--batch-73c).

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
