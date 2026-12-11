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


---

## Individual Project Implementation

**Developer:** Saneh
**Enrollment Number:** 25113124
**GitHub:** saneh-gh
**Project:** Deepfake Detection - Image and Video Analyzer
**Status:** In Development

## Project Objective

To develop an intelligent deepfake detection system
that identifies potentially manipulated images and
videos using computer vision, deep learning,
and transfer learning techniques.

## Proposed Methodology

### 1. Environment Setup
- Python
- Google Colab
- Git and GitHub
- PyTorch
- OpenCV
- Hugging Face

### 2. Dataset Collection
- Explore publicly available deepfake datasets.
- Collect real and manipulated facial samples.
- Prepare balanced evaluation datasets.

### 3. Data Preprocessing
- Extract frames from video files.
- Detect faces using MediaPipe.
- Crop and resize facial images.
- Apply image normalization.

### 4. Model Implementation
- Explore pre-trained deepfake detection models.
- Implement a suitable CNN or Vision Transformer.
- Compare model prediction performance.
- Apply transfer learning if required.

### 5. Image Analysis
- Upload and process facial images.
- Identify potentially manipulated content.
- Display Real or Fake predictions.
- Show model confidence scores.

### 6. Video Analysis
- Extract selected frames from uploaded videos.
- Perform face detection on individual frames.
- Analyze frame-level predictions.
- Generate an overall video prediction.

### 7. Model Evaluation
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- False Positive Rate

### 8. Proposed Innovation
- Generate visual heatmaps for supported models.
- Compare real and fake prediction probabilities.
- Display video manipulation scores over time.
- Flag low-confidence predictions for manual review.

### 9. Web Application
- Develop an interactive Gradio application.
- Support image and video uploads.
- Display predictions and visual analysis.
- Provide a user-friendly interface.

### 10. Deployment
- Deploy the application on Hugging Face Spaces.
- Maintain proper GitHub documentation.
- Prepare a two-minute project demonstration.

## Project Limitations

The detection system may produce incorrect
predictions on unfamiliar or low-quality media.
Model confidence does not guarantee authenticity.
Results should be interpreted with caution.

## Development Progress

- [ ] Google Colab Setup
- [ ] Git Installation
- [ ] Repository Fork and Clone
- [ ] Branch Creation
- [ ] Git Configuration
- [ ] Dataset Collection
- [ ] Data Preprocessing
- [ ] Face Detection
- [ ] Model Implementation
- [ ] Image Detection
- [ ] Video Detection
- [ ] Model Evaluation
- [ ] Web Application
- [ ] Deployment
- [ ] Final Pull Request