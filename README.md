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
 
# My Implementation

## Progress
 
| Week | Focus | Status |
|---|---|---|
| 1 | CV and ML foundations, frame extraction, face cropping | Done |
| 2 | Pre-trained deepfake classifier + Streamlit image app | Planned |
| 3 | Video analysis, model comparison, evaluation report | Planned |
| 4 | Deployment, demo video, final documentation | Planned |
 
## Setup
 
Developed and tested on Ubuntu (Linux) with Python 3.12.
 
```bash
git clone https://github.com/gajeraps-creator/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/25116034-PRITESH-GAJERA
 
python3 -m venv venv
source venv/bin/activate          
pip install -r requirements.txt
```
Datasets and videos are not committed (see `.gitignore`). Create the folders and add your own files:
 
```bash
mkdir -p data/faces
# put a clear-face photo at data/sample.jpg and a short video at data/sample.mp4
```
 
Run all commands from the project root.
 
## Project Structure
 
```
Deepfake-Detector-TL/
├── data/                  # sample media and output crops (git-ignored)
│   └── faces/             # cropped faces are saved here
├── notebooks/             # Week 1 learning experiments
│   ├── images_tensor.py   # image -> NumPy array -> PyTorch tensor
│   └── vit_test.py        # pre-trained ViT classifier demo
├── src/
│   ├── __init__.py
│   ├── frames.py          # video -> sampled frames
│   ├── faces.py           # frame -> cropped faces
│   └── pipeline.py        # video -> saved face crops
├── requirements.txt
└── README.md
```
 
## Week 1: Frame Extraction and Face Cropping
 
### Pipeline
 
```
video  ->  sample every N-th frame  ->  detect faces  ->  crop with margin  ->  data/faces/
        (frames.py)                  (faces.py, MediaPipe)                    (pipeline.py)
```
 
- **`src/frames.py`** reads a video with OpenCV and returns every N-th frame (default `every_n=10`, `max_frames=30`). Frames are in BGR order, which is OpenCV's default.
- **`src/faces.py`** contains `FaceCropper`. It converts each frame to RGB, runs MediaPipe face detection, drops detections below `min_conf`, sorts faces left to right, and crops each one with a configurable `margin`. If MediaPipe is unavailable it falls back to OpenCV's Haar cascade.
- **`src/pipeline.py`** ties the two together and prints how many frames were processed, how many had no face, and how many crops were saved.
 
### Usage
 
```bash
python3 src/pipeline.py                      # uses data/sample.mp4
python3 src/pipeline.py data/other_video.mp4
python3 src/faces.py                         # quick test on data/sample.jpg
```
 
Output files are saved as `data/faces/frameXXX_faceN.jpg`, where `N` is the face's left-to-right position in that frame.
 
### Parameters
 
| Parameter | Where | Default | Meaning |
|---|---|---|---|
| `every_n` | `extract_frames` | 10 | Keep one frame out of every N |
| `max_frames` | `extract_frames` | 30 | Upper limit on sampled frames |
| `min_conf` | `FaceCropper` | 0.5 | Drop faces whose detection score is lower |
| `margin` | `FaceCropper` | 0.2 | Extra context around the box (fraction of box size) |
 
### Result on my test video
 
Test video: 73 frames, 960x960, 24 fps, showing 3 different people.
 
- Frames sampled: 8
- Frames with no face found: 0
- Face crops saved: 20 (2 to 3 faces per frame; a third person walks into the frame partway through)
 
The same person appears once in each sampled frame. This is expected, because the later stages classify every frame and combine the scores.
 
### Experiments
 
**Effect of `min_conf`** (3-person test video, 20 faces detected in total):
 
| `min_conf` | Crops kept |
|---|---|
| 0.5 | 20 |
| 0.7 | 18 |
| 0.8 | 13 |
| 0.9 | 4 |
 
Observations:
 
- MediaPipe's own `min_detection_confidence` argument did **not** change the output, even when set to 1.0. It is applied to an internal score before overlapping boxes are merged, so it does not filter the score the detector reports afterwards. I therefore filter on the reported score myself in `faces.py`.
- Faces with turned heads scored lowest (about 0.64 to 0.72), so a high threshold removes real faces first.
- For deepfake detection, a missed face is worse than an extra box, because the classifier cannot judge a face it never sees. I keep `min_conf` fairly low (0.5).
 
**Effect of `margin`:**

Observations:

When we run the code for different values of `margin` we get different crops.

| `margin` | Crops look like |
|---|---|
| 0.0 | major part is face |
| 0.2 | there is some background also |
| 0.9 | add some more background |
 
**Effect of `every_n`:** 

Observations:

When we change `every_n` parameter we get different number of frames which are captured. As number of frames differs number of faces cropped also differ.

| `every_n` | Number of frames | Number of faces cropped |
|---|---|---|
| 10 | 8 | 20 |
| 20 | 4 | 10 |
| 30 | 3 | 8 |
| 40 | 2 | 5 |

It's like as every_n becomes double number of frames are reduces by factor of 2.
 
### Limitations and failure cases
 
- **Partial faces at the frame edge:** a person leaving the frame gives a clipped crop that may confuse a classifier later.
- **Turned heads:** detection confidence is lower when someone looks away from the camera.
- **No identity tracking yet:** the pipeline does not know that the person in one frame is the same person in the next, so scores cannot yet be grouped per person.
- **Sampling can miss short events:** with `every_n=10` at 24 fps, anything shorter than about 0.4 s may fall between samples.
- **Single test video:** results above come from one clip with good lighting and are not a general accuracy measure.

