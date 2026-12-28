# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone -b feature/25114095-Vaibhav https://github.com/Git-VV18/Deepfake-Detector-TL.git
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

## Week 1: Foundations and face extraction

**Implemented**
- `src/image_basics.py`: load an image with OpenCV, convert BGR to RGB and grayscale, resize,
  centre-crop and convert to a tensor layout
- `src/tensor_basics.py`: how an image becomes a tensor and how a pretrained CNN classifies it
- `src/video_utils.py`: read a video, sample N evenly spaced frames or one frame every N
  seconds, and save frames
- `src/face_extraction.py`: detect and crop faces (MediaPipe Tasks face detector, with OpenCV
  fallbacks; a small model downloads automatically on first use)
- `src/run_week1.py`: video -> frames -> face detection -> bounding boxes -> face crops

**Libraries:** OpenCV, MediaPipe, PyTorch, torchvision, NumPy, Pillow, matplotlib

**How to run** (or open `notebooks/week1_demo.ipynb` in Colab)

    pip install -r requirements.txt
    python -m src.image_basics --image samples/test.jpg
    python -m src.tensor_basics --image samples/test.jpg
    python -m src.run_week1 --video samples/clip.mp4 --every-seconds 1

If no face is found in a frame, the script prints "Frame N: no face found" and continues.

**Test data:** one face image from the `djramirezp/face-classification-dataset` test split on
Hugging Face, and the scikit-image coffee image as the no-face test. The video is made from
these: a slow zoom on the face, then one second of the coffee image.

**Sample outputs** (in `docs/week1/`)

![image basics](docs/week1/image_basics.png)

![annotated frame](docs/week1/annotated/frame00010.jpg)

Also in that folder: `frames/` (extracted frames), `annotated/` (bounding boxes) and
`faces/` (cropped faces). Frame 30 has no face, and the script reports it.

**Learnings:** images are H x W x 3 arrays; OpenCV uses BGR order; models need resized,
normalised tensors with a batch dimension; cropping faces first lets the classifier focus on
the face instead of the background.

## Week 2: Pretrained detector and image app

### Model
- `prithivMLmods/Deep-Fake-Detector-v2-Model` on Hugging Face (Apache-2.0) .
- Architecture: Vision Transformer (`google/vit-base-patch16-224-in21k`) fine-tuned for
  real vs deepfake face images. Input: RGB image resized to 224x224. Labels: `Realism`
  and `Deepfake`.
- The model card reports 92.12% accuracy on its own test set.
- Limits from the card: may not generalise to other deepfake datasets; worse on
  low-resolution or heavily compressed images; images only.
- Inference: the processor resizes and normalises the face crop, the model outputs two
  logits, softmax turns them into probabilities that sum to 1, and `Fake >= 0.5` is shown as
  AI-Manipulated.

### Pipeline
`image -> face detection -> crop -> preprocessing -> classifier -> Real/Fake scores`

- `src/classifier.py`: loads the model and returns both class scores for a face
- `src/pipeline.py`: detects every face (up to 5) and classifies each one
- `src/predict.py`: command line version
- `app.py`: Streamlit app. Handles unreadable files, files over 10 MB, images with no face,
  and images with several faces.

### Run
    pip install -r requirements.txt
    streamlit run app.py
    python -m src.predict path/to/image.jpg

Or open `notebooks/week2_demo.ipynb` in Colab.

### Test data
Real and fake faces: 5 + 5 images from the `djramirezp/face-classification-dataset` test
split on Hugging Face, as labelled by that dataset. No-face image: the scikit-image coffee
photo. Two-face image: one real and one fake test image side by side. Test images are not
committed.


### Observations
- A handful of samples cannot show how accurate the model is.
