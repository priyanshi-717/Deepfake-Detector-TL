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



## Project Proposal

**Student Name:** Anirudh
**Enrollment Number:** 25116035

### Objective

To develop a Deepfake Detection Web Application
that classifies images and videos as real or
AI-manipulated using computer vision and deep learning.

### Proposed Methodology

1. Extract video frames using OpenCV.
2. Detect and crop faces using MediaPipe.
3. Preprocess the extracted facial images.
4. Use a pre-trained deep learning model for classification.
5. Evaluate model performance using suitable metrics.
6. Develop a user-friendly web application for detection.

### Technologies

- Python
- OpenCV
- MediaPipe
- PyTorch
- Hugging Face
- Streamlit or Gradio

### Project Status

Currently under development.
## Week 1 – Image and Video Processing

### Implementation

The Week 1 implementation focuses on building an
end-to-end video face extraction pipeline.

Input Video → Frame Extraction → Face Detection
→ Face Cropping → Saved Face Images

### Completed Features

- Image loading and resizing
- BGR to RGB colour conversion
- Image normalization and PyTorch tensor conversion
- Uniform video frame sampling
- Face detection using MediaPipe BlazeFace
- Face cropping with boundary validation
- Automatic saving of extracted faces
- Command-line interface for pipeline execution

### Libraries Used

| Library | Purpose |
|---|---|
| OpenCV | Image and video processing |
| NumPy | Array operations and frame sampling |
| MediaPipe | Face detection |
| PyTorch | Image tensor conversion |

### Project Structure

```text
Deepfake-Detector-TL/
├── src/
│   ├── image_processing.py
│   ├── frame_extraction.py
│   ├── face_detection.py
│   └── pipeline.py
├── sample_outputs/
├── requirements.txt
├── README.md
└── .gitignore
```

### Setup Instructions

1. Clone the repository:

```bash
git clone -b feature/25116035-Anirudh https://github.com/anirudhgandla/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

3. Download the MediaPipe BlazeFace model:

```bash
python -c "from urllib.request import urlretrieve; urlretrieve('https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite', 'blaze_face_short_range.tflite')"
```

### How to Run

```bash
python src/pipeline.py --video "input_video.mp4" --model blaze_face_short_range.tflite --output output_faces --num_frames 10
```

Replace input_video.mp4 with the path to your input video.

### Experimental Results

The pipeline was tested successfully in Google Colab
using a CPU runtime.

| Parameter | Result |
|---|---|
| Video resolution | 3840 x 2160 |
| Total video frames | 307 |
| Sampled frames | 10 |
| Frames with detected faces | 8 |
| Frames without detections | 2 |
| Saved face images | 8 |

### Sample Outputs

Extracted facial images are available in the
sample_outputs directory.

### Limitations

- Face detection depends on lighting, visibility
  and facial orientation.
- Testing has currently been performed on one video.
- Dependency installation in a fresh environment
  has not yet been independently verified.
- Deepfake classification is not yet implemented.

### Week 1 Status

The video face extraction pipeline has been
successfully implemented and tested.

The next stage will focus on deep learning,
CNNs, Vision Transformers and deepfake classification.
