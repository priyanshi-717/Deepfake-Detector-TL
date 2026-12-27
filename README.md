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


## Week 1: Getting faces from videos

This week I made a program that takes a video and saves the faces in it.
It does not detect deepfakes yet.

Video → Frames → Find face → Crop face → Save

### Files
- `src/image_processing.py`: practises basic image operations
- `src/extract_frames.py`: saves about one frame per second
- `src/detect_faces.py`: finds, boxes and crops faces

### Libraries I used
- OpenCV: read images and videos, crop and save
- MediaPipe: detect faces
- PyTorch: convert images to tensors
- NumPy: images are stored as arrays


### How to run
```bash
pip install -r requirements.txt
python src/image_processing.py
python src/extract_frames.py data/vd1.mp4
python src/detect_faces.py frames/vd1
```
Put your own `ph1.jpg` and `vd1.mp4` in a `data` folder first.

### Image basics
`image_processing.py` loads a photo, prints its size, changes BGR to RGB, resizes it, crops the middle and turns it into a tensor.
![Image processing output](sample_outputs/image_processing.png)
![Original](sample_outputs/ph1_original.png)
![Resized](sample_outputs/ph1_resized.png)
![Cropped](sample_outputs/ph1_cropped.png)

### What I added
- 20% extra space around each face
- A CSV report with confidence, blur score and face size

### Results
I tested two videos and got 16 frames from the first and 14 from the second.

![Face found](sample_outputs/vd1_boxed.jpg)
![Cropped face](sample_outputs/vd1_face.jpg)

### What I learned
- Images and tensors: An image is made of small dots called pixels, and each pixel has 3 colour numbers. A tensor is a box of these numbers that PyTorch can use. OpenCV stores it as (height, width, colour) in BGR order. I changed it to RGB and (colour, height, width).
- CNN: A CNN looks at small parts of an image using filters. First it finds simple things like edges, then bigger things like eyes and nose.
- ViT: A Vision Transformer cuts the image into small patches. It compares the patches with each other to understand the whole image.
- Pre-trained models: These models have already learned from a lot of data. I used MediaPipe's face detector, so I did not have to train my own.
- A problem I faced: At first I got only one frame from my video. The program had stopped to show an image and was waiting for a key press. I fixed it by showing the image after all frames were saved.
