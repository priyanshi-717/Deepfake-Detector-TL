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

## Week 1 Implementation — CV Foundations & Face Extraction

### Overview
Built the end-to-end computer vision preprocessing pipeline (`week1/week1_pipeline.ipynb`):

`Input Video → Frame Extraction (1 FPS) → MediaPipe Face Detection → Bounding Box Visualization → Cropped Face Storage`

### Key Components
1. **Image & Tensor Foundations:** Loaded images with OpenCV, converted color spaces (`BGR` to `RGB`), resized images to `224×224`, performed center cropping, and converted NumPy arrays into normalized PyTorch tensors (`[3, 224, 224]`).
2. **Video Frame Extraction:** Used `cv2.VideoCapture` to read video FPS/frame counts and extract frames at a 1-second interval into `data/extracted_frames/`.
3. **Face Detection & Cropping:** Used MediaPipe's `FaceDetector` (`blaze_face_short_range`) to detect facial bounding boxes, clamp coordinates safely within image bounds, skip frames with zero detections, save annotated previews, and export cropped faces to `data/cropped_faces/`.

### Libraries Used
- **OpenCV (`cv2`):** Image I/O, BGR↔RGB conversion, resizing, video decoding, and bounding-box drawing.
- **MediaPipe (`mediapipe`):** Real-time face detection (`BlazeFace`).
- **PyTorch (`torch`):** Converting image arrays into normalized `(C, H, W)` tensors.
- **NumPy & Matplotlib:** Array slicing/cropping and visual verification.

### How to Run
1. Open `week1/week1_pipeline.ipynb` in Google Colab.
2. The sample image and video are already in week1/samples/. The first cell clones this repo, so no upload is needed.
3. Run all cells sequentially (`Runtime → Run all`) to generate extracted frames, annotated bounding-box previews, and cropped face images.

### Sample Outputs
Annotated frames (green box = detected face) and cropped faces:

![annotated](week1/outputs/annotated/annotated_frame_0000.jpg)
![face](week1/outputs/faces/frame_0000_face_0.jpg)

### Experiment: frame sampling
- 1 frame per second: 14 frames
- 1 frame every 10 frames: 33 frames

### Limitations
- BlazeFace short-range works best for faces within about 2 m. Small or distant faces may be missed.
- Frames with no detected face are skipped.
