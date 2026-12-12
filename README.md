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
## Harsh's Project Plan – 25118031

### 1. Project Objective

The objective of this project is to develop an AI-powered Deepfake Detection System capable of analysing images and short videos to identify potentially manipulated facial content.

The system will extract facial regions, process them using pretrained deep learning models, and classify the input as Real or Fake. It will also provide confidence scores to help users understand the model's predictions.

### 2. Proposed Technology Stack

- **Programming Language:** Python
- **Image and Video Processing:** OpenCV
- **Face Detection:** MediaPipe / MTCNN
- **Deep Learning:** PyTorch
- **Pretrained Models:** Hugging Face Transformers / pretrained CNN or Vision Transformer classifiers
- **Data Processing:** NumPy and Pandas
- **Evaluation:** Scikit-learn
- **Frontend:** Streamlit or Gradio
- **Development Environment:** VS Code / Google Colab
- **Version Control:** Git and GitHub

### 3. Proposed Methodology

The project will be developed through the following stages:

1. **Input Processing:** Accept image files and short video uploads through the application interface.
2. **Frame Extraction:** Use OpenCV to extract selected frames from uploaded videos.
3. **Face Detection:** Detect and crop relevant facial regions using MediaPipe or MTCNN.
4. **Deepfake Classification:** Process the extracted faces through an appropriate pretrained deepfake classification model.
5. **Prediction Aggregation:** Combine predictions from multiple video frames to generate an overall video-level prediction.
6. **Result Visualisation:** Display the classification, confidence scores, and frame-level analysis through an interactive interface.

### 4. Implementation Roadmap

**Week 1 – Foundations and Preprocessing**
- Learn the required Python, computer vision and deep learning concepts.
- Set up the development environment.
- Understand image representation and video processing.
- Implement frame extraction and face detection.

**Week 2 – Initial Detection System**
- Explore suitable pretrained deepfake classification models.
- Understand model architecture and inference.
- Implement image-based Real/Fake classification.
- Build an initial application interface.

**Week 3 – Video Analysis and Evaluation**
- Extend the pipeline to short videos.
- Implement frame sampling and prediction aggregation.
- Evaluate the model on an appropriate labelled dataset.
- Analyse false positives, false negatives and model performance.

**Week 4 – Application Development and Documentation**
- Integrate the complete detection pipeline.
- Improve the interface and error handling.
- Prepare performance visualisations.
- Complete documentation and project demonstration.

### 5. Proposed Innovation

The project aims to go beyond a simple Real/Fake classification output by incorporating frame-level prediction analysis.

Planned features include:
- Frame-wise confidence score visualisation.
- A timeline showing prediction variations across sampled frames.
- Video-level prediction aggregation.
- An uncertainty indicator for low-confidence predictions.
- Comparative evaluation of different model configurations.

These features will provide users with a more informative understanding of the model's output.

### 6. Evaluation Strategy

The system will be evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- False-positive and false-negative analysis

The evaluation will use appropriately separated training and testing data, where applicable. Model performance and limitations will be documented honestly.

### 7. Limitations

The detector may not generalise to every deepfake generation technique or video quality. Predictions will therefore be treated as model estimates rather than definitive proof of media authenticity.

### 8. Expected Outcome

A functional deepfake detection application supporting image and short-video analysis, with an interactive interface, frame-level insights, model evaluation results, and proper technical documentation.

### 9. Future Scope

Possible future improvements include temporal video analysis, model comparison, improved generalisation, and more comprehensive detection techniques.