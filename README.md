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
| 2 | Pre-trained deepfake classifier + Streamlit image app | Done |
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
├── notebooks/             # experiments and evaluation scripts
│   ├── images_tensor.py   # Week 1: image -> NumPy array -> PyTorch tensor
│   ├── vit_test.py        # Week 1: pre-trained ViT classifier demo
│   ├── classify_faces.py  # Week 2: classify a folder of face images
│   ├── crop_folder.py     # Week 2: detect and crop faces from a folder of photos
│   ├── compare_models.py  # Week 2: both models on all test folders
│   ├── threshold_sweep.py # Week 2: effect of the Fake threshold
│   ├── margin_vs_score.py # Week 2: effect of crop margin on predictions
│   └── robustness_test.py # Week 2: blur / downscale / JPEG on real images
├── src/
│   ├── __init__.py
│   ├── frames.py          # video -> sampled frames
│   ├── faces.py           # frame -> cropped faces
│   ├── pipeline.py        # video -> saved face crops
│   └── classifier.py      # face crop -> Real/Fake probability (HuggingFace model)
├── app.py                 # Streamlit image detector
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
 
**Effect of `margin`** (every_n=10, min_conf=0.5, same 3-person video):
 
| `margin` | Crops | Average crop size | What the crop contains |
|---|---|---|---|
| 0.0 | 20 | 142 x 142 px | Tight detector box. Forehead, chin and the edge of the hair are partly cut off |
| 0.2 | 20 | 196 x 198 px | Whole face plus the hairline, jaw and a little neck |
| 0.4 | 20 | 247 x 255 px | Whole head, hair, shoulders and a lot of background (even part of a laptop) |
 
Observations:
 
- `margin` changes only the **size and content** of each crop, never the number of faces found.
- At 0.0 the box often clips the top of the forehead and the sides of the head. At 0.4 the face fills much less of the image, so a classifier would see more background than face.
- I chose **0.2**. My reasoning is that manipulated faces often show artifacts where the face blends into the head (hairline, jawline), so the crop should include that boundary without adding much background. This is a hypothesis, and I plan to check it in Week 2 by comparing classifier scores at different margins.
 
**Effect of `every_n`** (margin=0.2, min_conf=0.5). The test video has 73 frames at 24 fps, about 3 seconds:
 
| `every_n` | Frames sampled | Crops | Faces per sampled frame |
|---|---|---|---|
| 5 | 15 | 37 | 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 2, 2 |
| 10 | 8 | 20 | 2, 2, 2, 3, 3, 3, 3, 2 |
| 20 | 4 | 10 | 2, 2, 3, 3 |
| 40 | 2 | 5 | 2, 3 |
 
Observations:
 
- The number of crops falls almost in proportion to `every_n`. Since every crop will later be sent through the classifier, `every_n` directly controls how long analysis takes.
- At `every_n=5` (0.2 s apart) neighbouring frames are nearly identical because the people move slowly, so the extra crops add little new information.
- The third person walks in around frame 30. Every setting caught them, but at `every_n=40` only one sampled frame contains them. A short event could easily fall between samples.
- `extract_frames` also stops at `max_frames=30`. With a small `every_n` on a long video, that cap is reached early and the rest of the video is never analysed (for example `every_n=5` only covers the first 150 frames, about 6 seconds).
- I use `every_n=10` for short clips. For longer videos I would raise `every_n` or `max_frames` to cover the whole clip.
 
 
### Limitations and failure cases
 
- **Partial faces at the frame edge:** a person leaving the frame gives a clipped crop that may confuse a classifier later.
- **Turned heads:** detection confidence is lower when someone looks away from the camera.
- **No identity tracking yet:** the pipeline does not know that the person in one frame is the same person in the next, so scores cannot yet be grouped per person.
- **Sampling can miss short events:** with `every_n=10` at 24 fps, anything shorter than about 0.4 s may fall between samples.
- **Single test video:** results above come from one clip with good lighting and are not a general accuracy measure.

## Week 2: Pre-Trained Deepfake Classifiers and Streamlit App
 
### What was built
 
- **`src/classifier.py`** contains `DeepfakeClassifier`, a wrapper around a HuggingFace image-classification model. It converts the OpenCV (BGR) crop to RGB, applies the model's own preprocessing, runs the model without gradients, and applies softmax to get probabilities. It finds the "fake" output by **reading the model's label names**, not by assuming a position.
- **`app.py`** is a Streamlit app: upload an image, detect and crop every face (Week 1 code), classify each face, and show a Real/Fake verdict with the fake probability. Sidebar controls: model choice, face detection confidence, crop margin and the Fake threshold.
 
Run the app from the project root:
 
```bash
streamlit run app.py
```
 
### Models
 
| Model | Architecture / license | Label order |
|---|---|---|
| `dima806/deepfake_vs_real_image_detection` (Model A) | ViT, Apache-2.0 | `{0: Real, 1: Fake}` |
| `prithivMLmods/Deep-Fake-Detector-Model` (Model B) | ViT | `{0: Fake, 1: Real}` |
 
The two models list their labels in **opposite order**. Looking up the "fake" index by label name is therefore necessary: hard-coding index 1 would have inverted Model B.
 
### Test sets
 
All test images are cropped to the face before classification. None of them are committed to the repository.
 
| Set | Size | Ground truth | Source |
|---|---|---|---|
| `test/real` | 20 | Real | Kaggle Face Dataset |
| `test/fake` | 20 | Fake | Kaggle Face Dataset |
| `test/real_world` | 14 face crops | Real | Pexel Real People Data |
| `faces` | 20 face crops | Real | the 3-person stock video from Week 1 |
 
### Results
 
Correct predictions at the default threshold (0.5):
 
| Folder (true label) | Model A | Model B |
|---|---|---|
| `test/real` (Real) | 19/20 | 11/20 |
| `test/fake` (Fake) | 20/20 | 6/20 |
| **Clean test set total** | **39/40 (97.5%)** | **17/40 (42.5%)** |
| `test/real_world` (Real) | 2/14 | 13/14 |
| `faces` (Real, video) | 3/20 | 11/20 |
 
**Threshold sweep, Model A** (fake threshold vs. images flagged as Fake):
 
| Threshold | Fakes caught | Clean reals flagged | Real-world reals flagged |
|---|---|---|---|
| 0.05 | 20/20 | 1/20 | 13/14 |
| 0.3 | 20/20 | 1/20 | 12/14 |
| 0.5 | 20/20 | 1/20 | 12/14 |
| 0.7 | 20/20 | 1/20 | 11/14 |
| 0.9 | 20/20 | 1/20 | 11/14 |
 
**Threshold sweep, Model B:**
 
| Threshold | Fakes caught | Clean reals flagged | Real-world reals flagged |
|---|---|---|---|
| 0.05 | 19/20 | 19/20 | 3/14 |
| 0.1 | 19/20 | 17/20 | 2/14 |
| 0.2 | 14/20 | 15/20 | 1/14 |
| 0.3 | 13/20 | 15/20 | 1/14 |
| 0.5 | 6/20 | 9/20 | 1/14 |
| 0.7 | 2/20 | 4/20 | 1/14 |
| 0.9 | 1/20 | 2/20 | 1/14 |
 
**Image quality on real images (Model A, 20 clean real images):** predicted Fake: original 1/20, downscaled 1/20, blurred 0/20, JPEG quality 20: 1/20.
 
**Crop margin on the video faces (Model A, 20 crops):**
 
| Margin | Predicted Fake | Mean fake probability |
|---|---|---|
| 0.0 | 18/20 | 0.901 |
| 0.1 | 18/20 | 0.891 |
| 0.2 | 17/20 | 0.848 |
| 0.4 | 14/20 | 0.735 |
 
### Crop margin sweep (full pipeline: detect face, crop with margin, classify)
 
After the first round of results I swept the crop margin from 0.0 to 1.0 on every set. Each detected face is one sample, so the totals are crops, not images. If no face was found, the whole image was used. A margin of 1.0 means the box is enlarged by 100% of its size on every side.
 
**Model A (`dima806/deepfake_vs_real_image_detection`)**, correct predictions:
 
| Margin | `test/real` (Real) | `test/fake` (Fake) | `photos` (Real) | `video` (Real) |
|---|---|---|---|---|
| 0.0 | 3/23 | 22/22 | 1/15 | 2/20 |
| 0.2 | 6/23 | 22/22 | 4/15 | 3/20 |
| 0.4 | 14/23 | 22/22 | 8/15 | 6/20 |
| 0.6 | 19/23 | 22/22 | 10/15 | 8/20 |
| 0.8 | 21/23 | 22/22 | 11/15 | 14/20 |
| 1.0 | 22/23 | 22/22 | 13/15 | 19/20 |
| 1.25 | 22/23 | 21/22 | 13/15 | 20/20 |
| 1.5 | 22/23 | 22/22 | 13/15 | 20/20 |
| 2.0 | 22/23 | 22/22 | 13/15 | 20/20 |
 
**Model B (`prithivMLmods/Deep-Fake-Detector-Model`)**, correct predictions:
 
| Margin | `test/real` (Real) | `test/fake` (Fake) | `photos` (Real) | `video` (Real) |
|---|---|---|---|---|
| 0.0 | 21/23 | 2/22 | 15/15 | 19/20 |
| 0.2 | 14/23 | 2/22 | 14/15 | 11/20 |
| 0.4 | 12/23 | 5/22 | 14/15 | 6/20 |
| 0.6 | 12/23 | 8/22 | 13/15 | 4/20 |
| 0.8 | 10/23 | 6/22 | 11/15 | 1/20 |
| 1.0 | 11/23 | 7/22 | 10/15 | 0/20 |
 
### Findings
 
1. **For Model A, crop framing was the main cause of the failures.** With tight crops it labels almost every real face as Fake (margin 0.0: 3/23, 1/15 and 2/20 real faces correct). With a wide margin of 1.0 it gets 22/23 clean real, 22/22 fake, 13/15 real-world photos and 19/20 video faces correct, which is 76 of 80 crops (95%). My earlier conclusion that Model A "fails on real-world data" was therefore mostly caused by my own crop being too tight for this model, and not only by a difference between datasets.
2. **The clean test images show the same effect.** Classified as they came, `test/real` scored 19/20. Passed through my face cropper at margin 0.0, which crops tighter than the original images, the same kind of image scored 3/23. Nothing about the images changed except the framing.
3. **A hypothesis for why (not verified):** the model seems to expect faces framed with hair, forehead and some surroundings, as in its training images, and treats a tight crop as unlike anything it knows. I have not checked the framing of its training data.
4. **Model B reacts to framing in the opposite direction and does not separate real from fake at any margin.** With tight crops it says "Real" for almost everything (only 2/22 fakes caught at margin 0.0). With wide crops it says "Fake" more often (0/20 real video faces correct at 1.0), and it catches at most 8/22 fakes. Its best results always come from a bias toward one label, so I do not consider it usable on this data.
5. **Image quality was not the explanation.** Blurring, downscaling and heavy JPEG compression of clean real images did not make Model A call them Fake (robustness test).
6. **Preprocessing has to match the model.** The cropper that suits one model can break another, so the margin should be chosen per model and reported alongside any accuracy figure.
7. **For Model A the improvement levels off from a margin of about 1.25.** From 1.25 to 2.0 the results are the same (22/23, 21 to 22/22, 13/15, 20/20), so I use a margin of **1.5** as the default for this model: 77 of 80 crops correct (96%). The single missed fake at 1.25 is one image out of 22, which I treat as noise, and I did not choose the margin on that. Only `photos` and `video` really test wide margins, because the other two sets are already tight face images, so a margin above about 1.0 simply includes the whole image there.
 
### Failure analysis (Model A, margin 1.5)
 
Across `test/real`, `test/fake` and `photos` (60 crops), Model A made 3 mistakes (57/60 correct). The video faces were all correct (20/20).
 
| Image | True label | Predicted | Fake probability |
|---|---|---|---|
| `test/real/real_18.jpg` | Real | Fake | 0.998 |
| `photos/Pasted image.png` | Real | Fake | 0.928 |
| `photos/Pasted image (12).png` | Real | Fake | 0.749 |
 
- All three errors are **false alarms** (real faces called Fake). No fake image was missed at this margin.
- Two of the three are real-world photos saved as PNG screenshots ("Pasted image"), and the third is a clean-set image the model is almost certain is fake (0.998).
- What these three images have in common: TODO: open the three images (and their crops) and write your own observation, for example head pose, glasses, lighting, image size or whether the photo looks retouched or filtered.
 
### Limitations of this evaluation
 
- Small samples (15 to 23 crops per set), so the percentages are rough.
- **The margin was chosen using the same images that are reported**, so the 95% for Model A at margin 1.0 is optimistic.
- **The fake test images are already tight face images from one dataset.** A wide margin cannot add context to them, so I have not tested whether Model A still catches fakes inside full scenes at a wide margin. Week 3 tests this with full frames from a benchmark such as FaceForensics++ or Celeb-DF.
- Model A was swept up to a margin of 2.0, where results stayed flat; Model B was only swept up to 1.0.
- Real and fake test images come from one dataset, so a model could separate them by source and not by manipulation.
- The earlier threshold sweeps were run before I found the margin effect. They should be repeated at the better margin.
- Only two models were tested, on single images, not full videos.


