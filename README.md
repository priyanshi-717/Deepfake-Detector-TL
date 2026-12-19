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

# Week 1: Face Extraction Pipeline

**By:** Gunakala Piyoosh Pranav (24114038)

```
Input video → Frame extraction → Face detection → Face cropping → Saved face images
```

## How it works

1. **Frames:** OpenCV reads the video and keeps one frame per second (`step = fps × seconds`).
2. **Detection:** MediaPipe BlazeFace finds faces. It shrinks its input to 128 × 128, so small faces get lost in a wide frame. We therefore also search overlapping square tiles, then remove duplicate boxes using IoU.
3. **No face:** the frame is counted and skipped.
4. **Cropping:** the box is made 50% bigger and square, then moved back inside the frame if needed. The face is never stretched.
5. **Saving:** each crop is resized to 224 × 224, the usual input size for pre-trained CNNs and ViTs.

## Files

| File | Purpose |
|---|---|
| `notebooks/week1_pipeline.ipynb` | Images, tensors, video, detection and cropping, explained cell by cell |
| `notebooks/week1_cnn_and_vit.ipynb` | How CNNs, ViTs and pre-trained models work, with small demos |
| `src/face_pipeline.py` | The full pipeline as a script |
| `src/download_assets.py` | Downloads the face model and sample videos (about 22 MB) |
| `src/check_setup.py` | Checks that every library is installed |

## How to run

Tested with Python 3.11 on Windows.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python src/download_assets.py
python src/face_pipeline.py data/samples/face-demographics-walking.mp4
```

Use `--every 0.5` to take a frame every half second. Results are saved in `outputs/<video name>/` as `frames/`, `boxes/` and `faces/`.

Open the notebooks in VS Code or Jupyter. Run `week1_pipeline.ipynb` first.

## Results

One frame per second, on two sample videos:

| Video | Frames | Faces (whole frame only) | Faces (with tiles) | Frames with no face found |
|---|---|---|---|---|
| `face-demographics-walking.mp4` | 61 | 4 | **15** | 51 |
| `head-pose-face-detection-female.mp4` | 135 | 135 | 135 | 0 |

Many of the 51 frames show an empty corridor. In the others, people are too far away to be detected.

**Tiles find faces that the whole-frame search misses**

![Detection without and with tiles](screenshots/tiles_comparison.png)

**From the detected box to the final crop**

![Crop steps](screenshots/crop_steps.png)

**Saved faces**

![Faces from the walking video](screenshots/faces_walking.png)
![Faces from the head-pose video](screenshots/faces_head_pose.png)

## Libraries

OpenCV (images and video), MediaPipe (face detection), PyTorch and torchvision (tensors and models), NumPy (arrays), Matplotlib (plots).

## Limits

- Faces far from the camera are still missed.
- Only two indoor videos were tested.

Sample videos: [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos), CC BY 4.0. Frames were cropped, resized and marked with boxes.
