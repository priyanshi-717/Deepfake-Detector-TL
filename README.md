# Deepfake Detector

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
  - _Milestone:_ Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
  - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
  - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
  - _Milestone:_ Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
  - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
  - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
  - _Milestone:_ Video-ready detector + accuracy/confusion matrix report.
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

- [ ] End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ] Deployed Streamlit / HuggingFace Spaces web app
- [ ] GitHub repo with accuracy notes + 2-minute demo video

---

# Proposed Methodology — Chaitanya Garg (25114020)

## 1. Approach

Instead of running an off-the-shelf HuggingFace classifier, I will **fine-tune my own model** on cropped faces and evaluate it with leakage-free, video-level splits.

**Pipeline:** media → frame sampling → face detection → crop (30% margin, 224×224) → fine-tuned classifier → per-frame fake probability → temporal aggregation → video-level verdict + confidence → web app.

## 2. Face extraction

- Detector: MTCNN (facenet-pytorch); MediaPipe as a faster alternative if speed is an issue.
- 16 frames sampled uniformly per video; largest face selected and followed across frames with an IoU tracker. Frames with no face are skipped, not fabricated.

## 3. Model

- Pretrained backbone (EfficientNet-B0 via `timm`, ImageNet weights) with a binary head, fine-tuned end to end.
- AdamW, cosine learning-rate schedule, mixed precision, class-weighted loss if the data is imbalanced.
- Augmentation: horizontal flip, JPEG compression, blur / downscaling, so the model doesn't depend on compression artifacts alone.
- Stretch goal: a second backbone (CLIP ViT-B/16 + linear head) for comparison.

## 4. Data

<FaceForensics++ (though not so sure about that now, depends on access) / Celeb-DF / Kaggle subset — will be updated once access is confirmed>. Splits are made by video **and identity**, so no person appears in more than one of train/val/test; a unit test enforces this.

## 5. Evaluation

- Frame-level and video-level AUC, EER, accuracy, and a confusion matrix.
- Analysis of failure cases (pose, lighting, compression).
- Stretch goal: cross-dataset test (train on one dataset, test on another).

## 6. Timeline

| Week | Goal                                                 |     |
| ---- | ---------------------------------------------------- | --- |
| 1    | Data + face-extraction pipeline, leakage-free splits |     |
| 2    | Fine-tune the classifier, baseline metrics           |     |
| 3    | Video pipeline, evaluation, failure analysis         |     |
| 4    | Streamlit/Gradio app, deployment, README, 2-min demo |     |

## 7. Deliverables

the required ones as stated in the PS
