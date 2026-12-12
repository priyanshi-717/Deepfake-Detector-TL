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

#deepfake detector - initial contribution


#project overview
This project focused on developing a Deepfake Detection system to identiy AI-generated image and video .

#Objective

1.Understand the fundamentals of deepfake generation and detectio
2.Explore pre-trained deep learning models for real and fake classification.
3.Develop an image and video preprocessing pipeline.
4.Evaluate model performance using appropriate evaluation metrics.
5.Build an interactive application for deepfake detection

#Proposed Technology Stack

1.Programming Language: Python
2.Deep Learning: PyTorch
3.Computer Vision: OpenCV, MediaPipe
4.Pre-trained Models: Hugging Face Transformers
5.Data Processing: NumPy, Pandas
6.Visualization: Matplotlib, Seaborn
7.eb Application: Streamlit

#Current Progress

Initial project exploration and technology selection. Model selection, experimentation, and implementation will be carried out in subsequent stages.

Contributor
Ankit (Github: ankitcyg780) 