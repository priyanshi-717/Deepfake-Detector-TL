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

## week 1 progress -------------------
# Deepfake Detector — Week 1: Video Processing, Face Detection & Tensor Pipeline

This repository implements the Week 1 preprocessing pipeline for a deepfake detection project. It takes a raw video file, extracts frames, detects and crops human faces, and converts a frame into a normalized PyTorch tensor ready for deep learning models.

End-to-End Pipeline:
`Input Video (sample_video.mp4) → Frame Extraction (frames/) → Face Detection & Cropping (faces/ & outputs/) → PyTorch Tensor (Image_processing.py)`

---

## Project Structure

```text
Deepfake-Detector-TL/
├── video_to_frame.py       # Reads a video and extracts 1 frame per second
├── face_detection.py       # Finds faces, draws bounding boxes, and saves cropped faces
├── Image_processing.py     # Converts an image into a normalized PyTorch tensor
├── requirements.txt        # Core Python dependencies
├── sample_video.mp4        # Input test video (kept out of Git if large)
├── frames/                 # Output: extracted video frames (.jpg)
├── faces/                  # Output: cropped face images (.jpg)
└── outputs/                # Output: frames with green bounding boxes drawn (.jpg) 

## Setup & How to Run

### 1. Prerequisites
* Python 3.10+ (or Anaconda/Miniconda)
* Place your test files in the project root folder (`Deepfake-Detector-TL/`):
  * `sample_video.mp4` — A short video clip (10–15 seconds) containing a clear face.
  * `sample.jpg` — A sample image containing a face.

### 2. Environment Setup
1. **Create and activate the Conda environment:**
   conda create -n deepfake_env python=3.11 -y
   conda activate deepfake_env
   then to run write the code in the terminal with the new sample

# Step 1: Extract 1 frame per second from sample_video.mp4 into frames/
python video_to_frame.py

# Step 2: Detect, box, and crop faces from both sample.jpg and all images in frames/
python face_detection.py

# Step 3: Load a frame, convert BGR→RGB, resize to 224×224, and output a PyTorch tensor
python image_processing.py