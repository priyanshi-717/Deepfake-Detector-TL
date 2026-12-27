# Deepfake Detector

An AI and Computer Vision web app that inspects images and short videos
frame-by-frame to classify faces as **Real** or **AI-Manipulated**
with confidence scores.

## Contributor

- **Name:** Veguru Nithin Reddy
- **Enrollment Number:** 25114100
- **GitHub:** [@V-Nithin-Reddy](https://github.com/V-Nithin-Reddy)
- **Mentor:** Priyanshi Patel
- **Vertical:** Software (AI / Computer Vision)

## Problem Statement

AI-generated faces and deepfake videos can fool human viewers, increasing
risks of misinformation and impersonation. Manual inspection is unreliable,
and processing raw full-frame videos directly is slow because most pixels
belong to the background.

This project builds an automated pipeline that isolates faces from images
or videos, evaluates them with pre-trained deep learning models, and
displays clear **Real vs. Fake** confidence scores in a web app.

## Proposed Methodology

Instead of training models from scratch, the system uses transfer learning
with OpenCV, MediaPipe, PyTorch, and pre-trained HuggingFace classifiers.

### System Pipeline

`Input Media` -> `Frame Sampling` -> `Face Detection` ->
`Preprocessing` -> `AI Classifier` -> `Web Output`

#### 1. Input Media and Frame Sampling (OpenCV)

- **Input:** Uploaded image or short video file
- **Process:**
  - Load images directly as a single frame
  - Read videos via `VideoCapture`
  - Sample evenly spaced frames (e.g., 1 frame/sec) to skip duplicates
- **Output:** Selected raw frames

#### 2. Color Conversion and Face Detection (OpenCV + MediaPipe)

- **Input:** Raw frames in BGR format
- **Process:**
  - Convert frames from `BGR` to `RGB`
  - Detect face bounding boxes and confidence scores
  - Skip frames with 0 faces and handle multi-face frames separately
- **Output:** Verified face bounding boxes

#### 3. Face Cropping and Preprocessing (OpenCV + NumPy)

- **Input:** Detected face coordinates on RGB frames
- **Process:**
  - Add 15-20% padding around each box (clamped to frame limits)
  - Preserve jawline and hairline blending artifacts
  - Crop each face and resize to `224x224`
  - Convert arrays into normalized PyTorch tensors
- **Output:** Tensor of shape `(Batch, 3, 224, 224)`

#### 4. Deepfake Classification (PyTorch + HuggingFace)

- **Input:** Preprocessed face tensors
- **Process:**
  - Run inference using a pre-trained CNN or Vision Transformer (ViT)
- **Output:** Per-face **Real** vs. **Fake** probability scores

#### 5. Temporal Aggregation and Benchmarking (Video + Evaluation)

- **Input:**
  - Frame-level predictions (for videos)
  - Public benchmark samples (FaceForensics++ / Celeb-DF)
- **Process:**
  - Combine frame scores across time (mean and peak suspicious frames)
  - Compare two pre-trained models using accuracy and a confusion matrix
- **Output:** Video-level verdict and model evaluation metrics

#### 6. Interactive Web Interface (Streamlit)

- **Input:** User-uploaded image or short video
- **Process:**
  - Run the end-to-end pipeline and format visual results
- **Output:**
  - Final verdict and confidence percentage
  - Cropped face previews and flagged video frames

## Tech Stack

- **Language:** Python
- **Computer Vision:** OpenCV, MediaPipe, NumPy, Pillow
- **Deep Learning:** PyTorch, HuggingFace Transformers
- **Evaluation:** Matplotlib, scikit-learn
- **Web App and Hosting:** Streamlit, Streamlit Cloud / HuggingFace Spaces

## 4-Week Implementation Plan

### Week 1: Python CV and ML Foundations *(Completed)*

- **Focus:** OpenCV, MediaPipe, PyTorch basics, and image tensors
- **Tasks:**
  - Set up Python environment (`requirements.txt`, `.venv`) and Google Colab notebook (`notebooks/week1_face_extraction.ipynb`)
  - Build image processing, video frame sampling, and face cropping scripts (`src/frame_sampler.py`, `src/face_detector.py`, `src/preprocessing.py`, `src/pipeline.py`)
  - Add CLI demo (`scripts/run_week1_demo.py`) and unit tests (`tests/test_week1_pipeline.py`)
- **Milestone:** Working Video -> Frame -> Face extraction pipeline (verified with 7 unit tests and real sample image/video)

#### Quick Start (Week 1 Pipeline)

```powershell
# Run unit tests
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Extract faces from an image or short video
.venv\Scripts\python.exe scripts\run_week1_demo.py path\to\image_or_video --sample-fps 1.0 --padding 0.2
```

For Google Colab, open [`notebooks/week1_face_extraction.ipynb`](notebooks/week1_face_extraction.ipynb) and run the cells top to bottom. Note that `mediapipe` 1.x uses the Tasks `FaceDetector` API, so `blaze_face_short_range.tflite` is downloaded automatically into `models/` (gitignored) on first run.

### Week 2: Pre-Trained Detector MVP *(Completed)*

- **Focus:** HuggingFace image deepfake classifiers and Streamlit UI
- **Tasks:**
  - Install `transformers`, `streamlit`, and `torchvision` (`requirements.txt`)
  - Implement Stage 4 ViT classifier wrapper (`src/classifier.py`) supporting `dima806/deepfake_vs_real_image_detection` and `prithivMLmods/Deep-Fake-Detector-v2-Model`
  - Build a Streamlit web app (`app.py`) for image upload, annotated bounding boxes, cropped face previews, and Real vs. Fake confidence display
  - Add unit tests for the classifier (`tests/test_week2_classifier.py`)
- **Milestone:** Working image deepfake detector web app (verified with 13 unit tests and live HuggingFace ViT inference)

#### Quick Start (Week 2 Web App)

```powershell
# Launch the Streamlit image deepfake detector
.venv\Scripts\streamlit.exe run app.py
```

The selected HuggingFace model downloads automatically on first run (cached under `~/.cache/huggingface/hub/`).

### Week 3: Video Analysis and Benchmarking *(Planned)*

- **Focus:** Temporal video aggregation and model evaluation
- **Tasks:**
  - Extend pipeline to short videos and aggregate per-frame scores
  - Compare two models on public benchmark samples (confusion matrix)
- **Milestone:** Video-ready detector and accuracy evaluation report

### Week 4: Polish, Deployment and Demo *(Planned)*

- **Focus:** Hosting, documentation, and presentation
- **Tasks:**
  - Deploy the app to Streamlit Cloud or HuggingFace Spaces
  - Finalize documentation and record a 2-minute demo video
- **Milestone:** Live deployed web app and complete repository
