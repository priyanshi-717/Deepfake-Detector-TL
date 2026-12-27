# Deepfake Detector

## I have currently retained the Mentor's description. Scroll down to find mine.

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

## Individual Project

**Name:** Kartikeyan PVJ  
**Enrollment Number:** 24323028

### Project Objective

To develop an end-to-end deepfake detection application
capable of identifying potentially manipulated faces in
images and videos using computer vision and deep learning.

### Project Status

- [x] Week 1 — Computer Vision and Deep Learning Foundations
- [ ] Week 2 — Pre-trained Deepfake Classification
- [ ] Week 3 — Video Analysis and Model Evaluation
- [ ] Week 4 — Web Application Deployment

---

## Week 1 — Foundations and Face Extraction

### Overview

The first week focuses on understanding fundamental
computer vision and deep learning concepts and developing
a reusable face extraction pipeline for images and videos.

The implemented pipeline automatically samples video frames,
detects faces using MediaPipe BlazeFace, extracts padded
face regions, and saves them for subsequent deepfake
classification.

### Concepts Covered

- Digital image representation and pixel manipulation
- Image resizing, cropping and colour conversion
- NumPy arrays and PyTorch tensors
- Image convolution and filtering
- Convolutional Neural Networks (CNNs)
- Vision Transformers (ViTs)
- Pre-trained models and transfer learning
- Video processing and frame extraction
- Face detection and facial keypoints
- Bounding box clipping and padded face extraction

### Libraries Used

| Library | Purpose |
|---------|---------|
| OpenCV | Image processing, video decoding and frame extraction |
| NumPy | Pixel manipulation and numerical operations |
| PyTorch | Tensor operations and CNN/ViT implementations |
| Torchvision | Deep learning model and image utilities |
| MediaPipe | Pre-trained face detection and facial keypoints |
| Matplotlib | Image and patch visualization |
| Pathlib | Platform-independent file path management |
| Argparse | Command-line argument handling |
| Datetime | Unique output directories for processing runs |

### Project Structure

```text
Deepfake-Detector-TL/
├── week1/
│   ├── fundamentals/
│   │   └── Image processing, tensors, CNN and ViT scripts
│   ├── experiments/
│   │   └── Video processing and face extraction scripts
│   ├── models/
│   │   └── Downloaded face detection model
│   ├── sample_inputs/
│   │   └── Local input images and videos
│   ├── outputs/
│   │   └── Generated frames and face crops
│   ├── screenshots/
│   │   └── Selected demonstration outputs
│   ├── display_utils.py
│   └── face_extraction.py
├── check_setup.py
├── requirements.txt
├── .gitignore
└── README.md
```

The model and generated output directories are excluded
from version control. Local sample media is ignored,
except for any intentionally tracked demonstration image.

### Face Extraction Pipeline

```mermaid
flowchart TD
    A[Input Video] --> B[OpenCV Video Decoding]
    B --> C[Frame Sampling]
    C --> D[BGR to RGB Conversion]
    D --> E[MediaPipe BlazeFace Detector]
    E --> F{Faces Detected?}
    F -->|Yes| G[Bounding Box Extraction]
    G --> H[Padding and Boundary Clipping]
    H --> I[Face Cropping]
    I --> J[Save Lossless PNG Images]
    F -->|No| K[Skip Face Extraction]
    J --> L[Processing Summary]
    K --> L
```

### Features Implemented

- Image loading and preprocessing
- Fixed-interval video frame extraction
- Batch image and video processing
- Face detection using a pre-trained BlazeFace model
- Facial bounding box and keypoint visualization
- Safe face cropping with configurable padding
- Handling frames without detected faces
- Multiple video input support
- Configurable frame sampling intervals
- Lossless PNG face extraction
- Unique output directories for each video processing run
- Processing statistics and face detection coverage
- Shared image display utility for large images

---

## Setup Instructions
Developed and tested using Python 3.13.0 on Windows
with CPU-based PyTorch.
### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Download the Face Detection Model

The project uses the MediaPipe BlazeFace Short Range model.

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force week1/models

Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite" -OutFile "week1/models/blaze_face_short_range.tflite"
```

Linux or macOS:

```bash
mkdir -p week1/models

curl -L "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite" -o week1/models/blaze_face_short_range.tflite
```

### 4. Prepare Sample Inputs

Create the `week1/sample_inputs/` directory if it does not
already exist.

Place a sample image and video inside it using the
following filenames for the demonstration scripts:

- `sample.jpg`
- `sample.mp4`

Use media containing clearly visible faces that you
have permission to process.

---

## Usage

Run the following commands from the repository root.

### Image Processing

```bash
python week1/fundamentals/01_image_basics.py
```

### CNN Fundamentals

```bash
python week1/fundamentals/09_cnn_basics.py
```

### Vision Transformer Fundamentals

```bash
python week1/fundamentals/11_vit_basics.py
```

The CNN and ViT scripts demonstrate model architecture
and tensor transformations. They are educational
implementations, not trained deepfake classifiers.

### Video Frame Extraction

```bash
python week1/experiments/14_frame_extraction.py
```

### Face Detection

```bash
python week1/experiments/16_face_detection.py
```

### Facial Keypoints

```bash
python week1/experiments/17_facial_keypoints.py
```

### Padded Face Cropping

```bash
python week1/experiments/21_padded_face_cropping.py
```

### Complete Video Face Extraction Pipeline

```bash
python week1/face_extraction.py --video week1/sample_inputs/sample.mp4
```

### Multiple Video Processing

```bash
python week1/face_extraction.py --video week1/sample_inputs/sample.mp4 week1/sample_inputs/sample2.mp4
```

Provide the actual paths to the videos being processed.

### Custom Sampling Interval and Padding

```bash
python week1/face_extraction.py --video week1/sample_inputs/sample.mp4 --interval 0.5 --padding 0.2
```

| Argument | Description | Default |
|----------|-------------|---------|
| --video | One or more input video paths | None |
| --interval | Sampling interval in seconds | 1.0 |
| --padding | Additional context on each side of the face | 0.2 |

### Batch Face Extraction from Images

First generate video frames:

```bash
python week1/experiments/14_frame_extraction.py
```

Then process the extracted frames:

```bash
python week1/face_extraction.py
```

### Command-Line Help

```bash
python week1/face_extraction.py --help
```

---

## Generated Outputs

The extracted video faces are stored in:

```text
week1/outputs/video_faces/
└── video_name.mp4/
    └── run_timestamp/
        ├── frame_000000/
        │   └── face_001.png
        └── frame_000030/
            └── face_001.png
```

Frame indices and the number of extracted faces depend
on the input video, sampling interval and detection results.

The pipeline reports:

- Total decoded frames
- Sampled frames
- Frames containing detected faces
- Total face detections
- Valid face crops
- Successfully saved faces
- Face detection coverage

Detection coverage represents the percentage of sampled
frames containing at least one detected face. It is not
a measure of deepfake classification accuracy.

---

## Sample Results

### Image Face Detection

![Face Detection](week1/screenshots/01_image_face_detection.png)

### Facial Keypoints

![Facial Keypoints](week1/screenshots/02_facial_keypoints.png)

### Padded Face Extraction

![Padded Face Crop](week1/screenshots/03_padded_face_crop.png)

### Video Frame Extraction

![Extracted Video Frame](week1/screenshots/04_video_frame_extraction.jpg)

### Video Face Extraction

![Extracted Video Face](week1/screenshots/05_video_face_crop.png)

### End-to-End Pipeline Execution

![Pipeline Summary](week1/screenshots/06_pipeline_summary.png)

---

## Current Limitations

- BlazeFace Short Range may miss small, distant,
  occluded or poorly illuminated faces.
- Frame sampling may miss events between sampled frames.
- Video timestamps are estimated using the reported FPS
  and may be approximate for variable-frame-rate videos.
- Face detection confidence is not deepfake confidence.
- Faces appearing across multiple frames are not
  tracked as unique identities.
- Deepfake classification has not yet been implemented.

---

## Future Work

- Integrate pre-trained deepfake classification models.
- Apply model-specific preprocessing to extracted faces.
- Generate Real/Fake predictions with confidence scores.
- Compare CNN and Vision Transformer based classifiers.
- Aggregate frame-level predictions into video-level results.
- Evaluate performance using suitable benchmark datasets.
- Develop and deploy an interactive web application.

---

## Week 1 Conclusion

The foundational computer vision pipeline has been
implemented, integrating video frame sampling, face
detection, padded face cropping and automated face
extraction.

This implementation establishes the preprocessing
foundation required for the next stage of the project:
pre-trained deepfake classification.


---

## Week 2 — Pretrained Deepfake Detection & Web Application

### Objectives

- Explore pretrained deep learning models using Hugging Face.
- Implement image preprocessing and model inference.
- Understand logits, softmax and classification confidence.
- Integrate the Week 1 face extraction pipeline.
- Develop an interactive Streamlit web application.
- Evaluate baseline model performance and limitations.

### Pretrained Model

| Parameter | Specification |
|---|---|
| Model | dima806/deepfake_vs_real_image_detection |
| Architecture | Vision Transformer (ViT-Base/16) |
| Parameters | 85,800,194 |
| Input resolution | 224 × 224 |
| Patch size | 16 × 16 |
| Hidden dimension | 768 |
| Transformer layers | 12 |
| Attention heads | 12 |
| Classes | Real, Fake |
| Execution device | CPU |

Model: https://huggingface.co/dima806/deepfake_vs_real_image_detection

### Detection Pipeline

Input Image
→ Face Detection (MediaPipe)
→ Padded Face Cropping
→ Image Preprocessing
→ Vision Transformer Inference
→ Softmax Probabilities
→ Real/Fake Classification
→ Annotated Output

### Implementation

#### detector.py

- Pretrained model and image processor loading.
- Automatic CPU/GPU device selection.
- Image preprocessing and tensor conversion.
- Model inference using PyTorch.
- Softmax-based classification probabilities.
- Reusable image prediction function.
- Multiple-image testing.
- Integration with the Week 1 face extraction pipeline.
- Individual face classification and bounding box annotation.
- Inference and processing time measurement.

#### app.py

An interactive Streamlit application providing:

- JPG, JPEG and PNG image uploads.
- Automatic multi-face detection.
- Configurable face detection confidence.
- Adjustable face crop padding.
- Real/Fake predictions for individual faces.
- Classification confidence and probability visualization.
- Annotated image output.
- Processing time statistics.
- Handling of images without detectable faces.
- Cached model loading.

### Experimental Evaluation

The custom PyTorch inference implementation was verified
against the Hugging Face image classification pipeline.
Both implementations produced matching predictions and
classification probabilities.

#### Effect of Face Cropping

| Image | Actual Class | Original Fake Score | Cropped Fake Score |
|---|---|---:|---:|
| sample3.jpg | Real | 0.08% | 91.89% |
| sample2.jpeg | Real | 0.06% | 5.32% |
| fake1.jpg | Fake | 0.21% | 7.26% |
| fake2.jpg | Fake | 0.34% | 97.32% |

Ground-truth labels are based on the experimental test
setup and have not been independently verified.

#### Performance Comparison

| Metric | Original Images | Cropped Faces |
|---|---:|---:|
| Accuracy | 50% | 50% |
| Fake Recall | 0% | 50% |
| Real Recall | 100% | 50% |
| False Positive Rate | 0% | 50% |

Average baseline CPU model inference time: 207.5 ms
per image, excluding face detection and preprocessing.

Face cropping significantly increased the model's
sensitivity to manipulated faces but also introduced
false-positive predictions.

The experiment demonstrates the importance of
preprocessing and model generalization. The four-image
test set is insufficient for a reliable assessment of
overall model accuracy.

### Application Screenshots

#### Application Home

![Application Home](week2/screenshots/01_application_home.png)

#### Single Face Analysis

![Single Face Analysis](week2/screenshots/02_single_face_analysis.png)

#### Multiple Face Analysis

![Multiple Face Analysis](week2/screenshots/03_multiple_face_analysis.png)

#### Classification Probabilities

![Face Probabilities](week2/screenshots/04_face_probabilities.png)

#### No-Face Handling

![No Face Detected](week2/screenshots/05_no_face_detected.png)

#### Detection Settings

![Detection Settings](week2/screenshots/06_detection_settings.png)

### Running the Application

Install the project dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application from the repository root:

```bash
python -m streamlit run week2/app.py
```

Open http://localhost:8501 in your browser.

### Application Testing

- [x] Single real face image
- [x] Single manipulated face image
- [x] Multiple-face image
- [x] Image without detectable faces
- [x] Adjustable face crop padding
- [x] Adjustable face detection confidence
- [x] Repeated image uploads and analysis

### Current Limitations

- Limited generalization of the baseline pretrained model.
- High-confidence incorrect classifications.
- Sensitivity to face cropping and preprocessing.
- Insufficient labelled evaluation samples.
- Classification scores are not calibrated probabilities
  of image authenticity.
- Web application currently supports images only.

### Future Improvements

- Evaluate alternative pretrained deepfake detectors.
- Test on larger labelled benchmark datasets.
- Compare accuracy, precision, recall and F1-score.
- Investigate preprocessing and padding strategies.
- Explore confidence calibration and threshold selection.
- Extend the web application to video analysis.

### Week 2 Outcome

Successfully developed a functional image-based deepfake
detection web application by integrating MediaPipe face
extraction with pretrained Vision Transformer inference.

The current model serves as an experimental baseline for
further evaluation and improvement in subsequent weeks.

---
