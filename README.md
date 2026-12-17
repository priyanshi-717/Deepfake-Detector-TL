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


---

## Contributor: Divisha (@divishakh)

## Proposed Methodology

### 1. Objective
Build a reproducible pipeline that takes an image or short video, extracts and crops faces, and classifies each face as **Real or AI-Manipulated** with a confidence score. Week 1 builds the data-preparation half of this pipeline (frames to faces); later weeks add the classifier, the web app and the evaluation.

### 2. Pipeline Overview

**Input (image/video) → Frame sampling → Face detection → Face cropping → Preprocessing → Pre-trained classifier → Score aggregation → Real/Fake verdict + confidence**

Each stage is a separate module in `src/` (`image_utils.py`, `video_utils.py`, `face_utils.py`) so it can be tested and replaced independently.

### 3. Stage-by-Stage Design

**3.1 Image fundamentals (OpenCV, NumPy, PyTorch)**
- Images are loaded as NumPy arrays of shape `(H, W, 3)` in **BGR** order, and converted to RGB before use with MediaPipe, matplotlib or any model.
- Resizing and cropping are done with array slicing and `cv2.resize`.
- For model input, an image is converted to a tensor: `HWC → CHW`, `uint8 → float32`, scaled to `[0, 1]`, then normalised with the mean/std the chosen pre-trained model expects.

**3.2 Frame extraction from video (OpenCV)**
- The video is opened with `cv2.VideoCapture`, and FPS and total frame count are read from its metadata.
- Frames are sampled at a fixed interval of `step = round(fps × interval_seconds)` (default: 1 frame per second). This gives temporal coverage without storing near-identical consecutive frames.
- Frames are saved as `video_name_frame_0001.jpg` in a separate output directory, so every face crop can be traced back to its source frame.
- Corrupt or unreadable frames are skipped and logged instead of crashing the run.

**3.3 Face detection (MediaPipe Face Detection)**
- MediaPipe's lightweight BlazeFace-based detector is used because it is fast and runs on a CPU, which suits Colab and a later deployed demo.
- A minimum detection confidence (starting at 0.5) is tuned on sample data to balance missed faces against false detections.
- Bounding boxes come back as relative coordinates. They are converted to pixel coordinates and **clamped to the frame boundaries**, and boxes are drawn on a copy of the frame for visual verification.
- Behaviour on edge cases:
  - **No face detected:** the frame is skipped and logged, and the pipeline continues.
  - **Multiple faces:** every face is cropped and saved with an index.
  - **Face at the frame edge:** the box is clamped, so cropping never goes out of bounds.
- MTCNN is kept as a fallback or comparison detector if MediaPipe misses faces on difficult inputs.

**3.4 Face cropping and standardisation**
- Each face box is expanded by a margin (starting at about 20-30%), because manipulation artifacts often appear along the face boundary, hairline and jaw.
- Crops are saved in a consistent format and later resized to the classifier's input size (for example 224×224) with the same normalisation used during that model's pre-training.

**3.5 Classification with a pre-trained model (Weeks 2-3)**
- Transfer learning is used instead of training from scratch, because a pre-trained CNN or Vision Transformer already encodes general visual features and the available data is small.
- An open-source deepfake classifier from HuggingFace is run on the cropped faces and returns Real/Fake probabilities.
- If time permits, a second model (CNN vs ViT) is compared, or the last layers are fine-tuned.

**3.6 Video-level aggregation (Week 3)**
- Per-frame scores are combined into one video-level prediction. Mean, max and top-k mean are compared, since a manipulation may appear in only some frames.

### 4. Evaluation Plan
- **Datasets:** small public subsets such as FaceForensics++ samples, Celeb-DF and Kaggle deepfake datasets.
- **Metrics:** accuracy, precision, recall, F1, ROC-AUC and a confusion matrix. False positives (real flagged as fake) get particular attention.
- **Leakage control:** train/test splits are made **by video, not by frame**, so frames of the same video never appear in both sets.
- **Week 1 checks:** the face-extraction stage is tested on at least one video with a clear face, one with multiple faces, one with no face, and one with a face near the edge. Results are shown as screenshots of bounding boxes and saved crops.

### 5. Known Challenges and Mitigation
| Challenge | Mitigation |
|---|---|
| Low light, blur, small or profile faces cause missed detections | Tune the confidence threshold, try MTCNN, log missed frames |
| Video compression hides or distorts manipulation artifacts | Evaluate on compressed samples and report the drop in accuracy |
| Models can fail on manipulation types or datasets they have not seen | Test across datasets and report limitations honestly |
| Colour-order bugs (BGR vs RGB) silently degrade results | Convert in one place and add a check in the utility function |

### 6. Reproducibility and Engineering Practices
- Clean structure: `notebooks/`, `src/`, `data/sample/`, `outputs/`.
- Pinned dependencies in `requirements.txt`, with setup and run instructions in the README.
- Commented, modular code, and meaningful commit messages as in the contribution guidelines.
- No credentials or private datasets are committed.

### 7. Timeline
- **Week 1:** environment setup, image and video processing, frame extraction, face detection and cropping.
- **Week 2:** pre-trained classifier on cropped faces and a Streamlit image demo.
- **Week 3:** video analysis, score aggregation, model comparison and evaluation.
- **Week 4:** deployment on HuggingFace Spaces or Streamlit Cloud, final README and demo video.

### 8. Tech Stack
Python, OpenCV, NumPy, PyTorch, MediaPipe, HuggingFace Transformers, Streamlit/Gradio, Google Colab, Git/GitHub