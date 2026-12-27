# Deepfake Detector

**Week 1 pipeline:** Input video → Frame extraction → Face detection → Face cropping → Saved face images
**Week 2 pipeline:** Input image → Face detection → Face cropping → Preprocessing → Classification → Real / AI-Manipulated scores

## Installation

```bash
git clone https://github.com/hs797/Deepfake-Detector-TL
cd Deepfake-Detector-TL
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The face detector model (`models/blaze_face_short_range.tflite`, ~224 KB) is committed in the repo. If it is missing, download it:

```bash
mkdir -p models
curl -o models/blaze_face_short_range.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite
```

## How to run

```bash
python src/face_extractor.py                                    # test.mp4, threshold 0.5
python src/face_extractor.py data/sample_videos/multi_face.mp4  # another video
python src/face_extractor.py data/sample_videos/no_face.mp4 0.6 # custom threshold
```

Results go to `outputs/frames/`, `outputs/annotated/` (boxes drawn) and `outputs/faces/` (cropped faces). Each run clears these folders. Test videos live in `data/sample_videos/` and are not committed.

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

## 🧑‍💻 My Approach (Proposed Methodology)

**Contributor:** Hitesh ([@hs797](https://github.com/hs797))

> This is an initial draft and will be refined as I progress through the weeks.

### Pipeline Overview
1. **Input:** image or short video uploaded through the web app
2. **Frame sampling (video):** extract N evenly spaced frames using OpenCV
3. **Face detection and cropping:** MediaPipe Face Detector (MTCNN as a fallback or comparison)
4. **Classification:** pre-trained deepfake classifier from HuggingFace, run on each cropped face
5. **Aggregation (video):** combine per-frame scores (mean / max / majority vote) into one verdict
6. **Output:** Real vs. AI-Manipulated label with a confidence score

### Planned Tech Stack
Python, OpenCV, MediaPipe, PyTorch, HuggingFace `transformers`, Streamlit (or Gradio)

### Models to Explore
- Primary: a pre-trained HuggingFace deepfake image classifier (to be finalized)
- Comparison (Week 3): a second model, to compare accuracy and false positives

### Evaluation Plan
- Accuracy, precision, recall, F1-score, confusion matrix
- Test on a small subset of FaceForensics++ / Celeb-DF / Kaggle deepfake data
- Analyze failure cases (compression, lighting, side-profile faces)

### Timeline
| Week | Focus |
|------|-------|
| 1 | Setup, OpenCV and PyTorch basics, frame extraction and face cropping |
| 2 | Run a pre-trained detector, build the Streamlit image app |
| 3 | Video pipeline, score aggregation, model comparison, metrics |
| 4 | Deploy to HuggingFace Spaces / Streamlit Cloud, demo video, final README |

### Planned Extras (optional)
- Grad-CAM heatmaps to highlight suspicious facial regions
- Confidence threshold slider in the UI

## Week 1 Notes
### Image representation: 
An image is a grid of pixels, stored as a NumPy array of shape (H, W, 3), with values 0-255 (uint8).
The 3 channels are the colors. OpenCV orders them BGR, matplotlib expects RGB, so I convert with cv2.cvtColor.

### Image operations:
Resizing with cv2.resize, which takes (width, height).
Cropping with NumPy slicing img[y1:y2, x1:x2] (rows first).
What I saw when the plane was resized to 224x224 (the aspect ratio changed).

### Image to Tensor:
PyTorch expects (C, H, W), so permute(2, 0, 1) reorders (H, W, 3) to (3, H, W).
Dividing by 255 scales values to the 0 to 1 range that models expect.
For my test image the tensor shape was (3, 414, 738).

### Video processing
The test video is 20 fps, 200 frames, 10 s. I save one frame every
`interval = int(fps * seconds)` frames using `frame_idx % interval == 0`.
With 0.5 s / 1 s / 2 s intervals this gave 20 / 10 / 5 frames.

### Face detection and cropping
I used the MediaPipe Tasks API with the BlazeFace short-range model, because
`mp.solutions` is not available in the installed version (1.4.0). The detector is
created once and reused for all frames. Boxes are in pixels `(x, y, w, h)`; crops add
15% padding and are clamped to the image bounds. Frames with no face are logged as
`[no face]` and skipped. Several faces in a frame are saved as `_face0`, `_face1`, ...

### Results
![Single face](assets/annotated_single_face.jpg)
![Multiple faces](assets/multi_face_annotated.jpg)
![No-face log](assets/no_face_log.png)
![False positive on a hood](assets/false_positive_hood.jpg)

| Threshold | no_face: frames with detections | multi_face: faces saved |
|---|---|---|
| 0.3 | 7 | 24 |
| 0.4 | 3 | 19 |
| 0.5 | 1 | 13 |
| 0.6 | 0 | 9 |
| 0.8 | 0 | 0 |

Observations :
- A close-up selfie scored 0.97; the group clip scored only 0.5 to 0.66.
- A hooded jacket was detected as a face at 0.50 (false positive); 0.6 removed it.
- At 0.3 the group clip found the most faces with no boxes on the painting or clothing, but the no-face clip had 7 false detections.
- Masked faces scored lower; a man was detected more often after removing his mask.
- No threshold was best for both clips, so I kept 0.5 as the default.

### Concept notes
**CNN:**
A CNN works with small filters that slide across the image. 
In my understanding, the early layers pick up simple things like edges, the later layers combine them into shapes, and the last layers decide the class. 
The same filter is reused across the whole image, which is why CNNs suit image tasks so well.

**Pre-trained models:** 
A pre-trained model is one that someone has already trained on a huge dataset. 
I can reuse it as it is, or fine-tune it on my own data, which is much cheaper than training from scratch because that needs far more data and compute. 
The face detector I used in this project, BlazeFace, is a pre-trained model: I loaded it from a `.tflite` file and ran it without training anything.

## Week 2: Image Deepfake Detection App

### Run the app
After installation, run this from the project root:
```bash
streamlit run app.py
```
The model weights download automatically on the first run, so internet is needed.

### Model
[buildborderless/CommunityForensics-DeepfakeDet-ViT](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT), a pre-trained Vision Transformer for detecting AI-generated images, loaded with Hugging Face Transformers. No training was done in this project.

### Implementation
1. MediaPipe BlazeFace detects faces.
2. Each face is cropped with 15% padding.
3. The model's image processor resizes, center-crops and normalizes it.
4. The model gives one logit; sigmoid turns it into the Fake score, and Real = 1 - Fake.
5. The higher score decides the label (0.5 cutoff).

Files: `app.py`, `src/pipeline.py`, `src/classifier_community.py`, `src/face_extractor.py`.

### Test results
Face crops, 0.5 cutoff:

| Model | Real correct | Fake correct |
|---|---|---|
| EfficientNet-B0 (FF++) | 4/15 | 10/14 |
| SigLIP (deepfake-detector-model-v1) | 15/15 | 3/14 |
| CommunityForensics ViT (chosen) | 15/15 | 14/14 |

### Real-image test
I ran the chosen model on 100 randomly sampled images (fixed seed) from a folder of 1024×1024 face photos. Faces were detected and cropped by the same pipeline as the app.

**Result: 100/100 real images were classified as Real** (0.5 cutoff).
This test contains only real photos, so it says nothing about detecting fakes.

### Observations and limitations
- Face swaps and other manipulated faces were often classified as Real, sometimes with over 90% confidence.
- A "Real" result does not prove that an image is authentic.
- Face detection worked in most group images with 3 to 6 clear, close faces. Small or distant faces may be missed.
- If no face is found, or the file is not a valid image, the app shows a message.

### Screenshots

#### Real prediction
![Real prediction 1](assets/real_prediction/1.png)
![Real prediction 2](assets/real_prediction/2.png)

#### Fake prediction (correctly detected)
![Fake prediction 1](assets/fake_prediction/1.png)
![Fake prediction 2](assets/fake_prediction/2.png)

#### Wrong prediction
![Wrong prediction](assets/false_prediction.png)

#### Multiple faces
![Group photo 1](assets/group_photo/1.png)
![Group photo 2](assets/group_photo/2.png)
![Group photo 3](assets/group_photo/3.png)

#### No face detected
![No face](assets/no_face.png)

#### Invalid file
![Invalid file](assets/invalid.png)