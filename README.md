# Deepfake Detector

A pipeline and web app that detects faces in an image, crops them, and classifies each face as Real or AI-Manipulated using a pre-trained Hugging Face model.

> This is a learning project built on pre-trained models. Its output is not reliable evidence that an image or video is real or fake. See [Limitations](#limitations).

## Installation

Clone the repository:

```bash
git clone https://github.com/doyamverma/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Create a Virtual Environment and Install dependencies:

```bash
python -m venv venv
venv\Scripts\activate          # Windows; on Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

The first run needs an internet connection. It downloads the MediaPipe face detector into models/ and the Hugging Face classifier weights into the Hugging Face cache (a few hundred MB, one time only).

## To Test

Run everything from the repository root.

### Web app
 
```bash
streamlit run app/app.py
```
 
Upload a JPG or PNG image. For every detected face the app shows the cropped face, the scores for both classes (`Realism` and `Deepfake`) and a verdict (Real or AI-Manipulated), followed by the uploaded image. If no face is found, or the file cannot be read as an image, the app shows a message instead of a result.

### Video app
 
```bash
streamlit run app/video_app.py
```
 
Upload a short video (mp4, mov or avi) and choose the frame sampling interval with the slider. The app takes one frame per interval, classifies the biggest face in each frame, and shows the number of frames sampled and used, the mean fake score and the verdict: **Deepfake** if the mean fake score is above 0.5, otherwise **Real**. If no face is found it shows a warning.

### Reproduce the dataset evaluation 
 
```bash
pip install kagglehub                       # only needed for the download
python -c "import kagglehub; kagglehub.login()"
python src/download_subset.py               # downloads the 40 videos into data/ff_c23/
python src/video_classifier.py              # scores them with both models and writes results/
```

### Face extraction from a video 
 
Put a video in `data/`, set `video_path` (and `frame_interval`, in seconds) at the top of `src/video_to_face_detection.py`, then run:
 
```bash
python src/video_to_face_detection.py
```
 
Frames are saved in `extracted_frames/` and face crops in `detected_faces/`. Both folders are cleared at the start of each run.

## How it works
 
```
Image or video
  -> (video only) one frame every N seconds
  -> Face detection (MediaPipe BlazeFace), biggest face per frame
  -> Face cropping (with a margin around the box); faces under 80 px are skipped
  -> Preprocessing (Hugging Face AutoImageProcessor: resize and normalise)
  -> ViT classifier -> logits -> softmax -> probability of "fake"
  -> (video only) mean of the frame scores = video score
  -> Deepfake if the fake score is above 0.5, otherwise Real
```
 
- **Transfer learning:** neither classifier was trained here. A pre-trained Vision Transformer was fine-tuned by its authors for this task, and this project only runs inference with it.
- **Logits and softmax:** the model outputs one raw score (logit) per class. Softmax turns them into two probabilities that add up to 1. The verdict is the class with the higher probability, so a 55/45 result means the model is barely sure.
- **Why crop the face:** the models' training data consists of face images, so the pipeline passes them a face crop instead of the whole photo. The detector and the classifier are separate models, so a missed face means no prediction.
- **Why average over frames:** one frame can be misleading, so the video verdict uses the mean of all usable frames. In the evaluation a video needs at least 3 usable frames to be scored.

## Models
 
Both are ViT-Base image classifiers fine-tuned from `google/vit-base-patch16-224-in21k`. They take one face image and know nothing about video.
 
| | Model B (used in both apps) | Model A (used in Week 2) |
|---|---|---|
| Name | [`hamzenium/ViT-Deepfake-Classifier`](https://huggingface.co/hamzenium/ViT-Deepfake-Classifier) | [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) |
| Task | Binary: authentic or manipulated image | Binary: `Realism` or `Deepfake` |
| Labels | `real` and `fake` | `Realism` and `Deepfake` |
| Training data | Trained on Openforensics Dataset. | Face images (real faces and deepfake faces) |
| License | MIT | Apache 2.0 |
 
**Why the model was changed:** in Week 3 both models were evaluated on the same FaceForensics++ videos. Model B separated real from fake videos much better, so it is now the default in both apps (see below). I could not tell from its model card whether its training data overlaps with FaceForensics++, so that possibility cannot be ruled out.

## Evaluation
 
**Data:** a small subset of [FaceForensics++](https://github.com/ondyari/FaceForensics) (Rössler et al., ICCV 2019), C23 compression, downloaded from a Kaggle copy. I used the first 20 videos (by ID) of `original` and the 20 matching videos of `Deepfakes`, so there are 20 real/fake pairs (e.g. `original/000.mp4` and `Deepfakes/000_003.mp4`). The data is for non-commercial research and education, so it is not included in this repository.
 
**Settings:** one frame every 3 seconds (4 to 16 frames per video), the biggest face in each frame, faces under 80 px skipped, the mean of the frame scores as the video score, threshold 0.5, fake is the positive class. Both models used exactly the same frames.
 
| | Model B: hamzenium | Model A: prithiv v2 |
|---|---|---|
| Accuracy | 36/40 = 90.0% (95% interval 77% to 96%) | 21/40 = 52.5% (38% to 67%) |
| Precision | 1.00 | 0.53 |
| Recall | 0.80 | 0.40 |
| F1 | 0.89 | 0.46 |
| ROC-AUC | 0.99 (0.96 to 1.00) | 0.63 (0.44 to 0.80) |
| Pairs where the fake scored higher than its real video | 20 of 20 | 13 of 20 |
| Confusion matrix (true real: predicted real, fake / true fake: predicted real, fake) | 20, 0 / 4, 16 | 13, 7 / 12, 8 |
 
Intervals: Wilson interval for accuracy, bootstrap over videos (5,000 resamples) for ROC-AUC.
 
<img src="results/confusion_matrix_hamzenium.png" width="350"> <img src="results/confusion_matrix_prithiv_v2.png" width="350">
 
What I observed:
 
- Model B flagged none of the 20 real videos (the highest real score was 0.29) and missed 4 of the 20 fakes, with scores of 0.08 to 0.43 (`004_982`, `005_010`, `012_026`, `015_919`). Its scores were very confident and stable from frame to frame.
- Model A was close to chance: it flagged 7 real videos and missed 12 fakes, and its frame scores varied much more within a video.
- The sampling interval changes the numbers. Model A scored 57.5% accuracy and ROC-AUC 0.66 when I sampled one frame per second (11 to 47 frames per video), against 52.5% and 0.63 at one frame every 3 seconds.
 
Caveats:
 
- Only one manipulation type (`Deepfakes`), 20 pairs, and the first 20 IDs, so the sample is small. The pairs are not fully independent: some fakes use a face from another video in the subset.
- Model B's training data is not documented on its model card as far as I could see, so the high scores may partly reflect similar training data. I cannot say how it would do on other manipulation types or other datasets.
- These numbers show that model B separated this subset well and model A did not. They do not show that either model detects deepfakes in general.

## Project structure
 
```
app/app.py                        image app (Streamlit)
app/video_app.py                  video app (Streamlit)
src/video_to_face_detection.py    face detection, cropping and frame extraction
src/image_classifier.py           classifier, scorer factory and the image pipeline (process_image)
src/video_classifier.py           video scoring and evaluation (metrics, confusion matrix)
src/download_subset.py            downloads the FaceForensics++ subset from Kaggle
notebooks/week_1.ipynb            Week 1 experiments (image/video basics, MediaPipe)
notebooks/week_2.ipynb            Week 2 practice (using the model pipeline on a test face)
results/                          metrics and confusion matrices of the Week 3 evaluation
screenshots/image_app/            image app screenshots
screenshots/video_app/            video app screenshots
requirements.txt
data/, models/, extracted_frames/, detected_faces/    input or generated files, not committed
```
 
To run the Week 1 notebook, put `goat.mp4` and `goat.jpg` (or any image and video that contain a face) in `data/` and run it.

## Screenshots
 
### Video app
 
The frame interval slider and the results for a FaceForensics++ `Deepfakes` video (the video itself is not shown), and for my own short clip at two different intervals.
 
<img src="screenshots/video_app/face_forensics_deepfake_test.png" width="500">
 
<img src="screenshots/video_app/real_frame_int_1_test.png" width="500"> <img src="screenshots/video_app/real_frame_int_2.5_test.png" width="500">
 
### Image app
 
All image app screenshots were taken with model B.
 
**Interface**
 
<img src="screenshots/image_app/interface.png" width="500">
 
**Images which were on Pinterest and labelled as AI-generated there:** the first is flagged as Deepfake, the second and third are called Real.
 
<img src="screenshots/image_app/fake_1_test.png" width="500"> <img src="screenshots/image_app/fake_2_test.png" width="500"> <img src="screenshots/image_app/fake_3_test.png" width="500">
 
**Image with several faces** (each face is classified separately)
 
<img src="screenshots/image_app/multi_face_test_3.png" width="500">
 
**No face in the image**
 
<img src="screenshots/image_app/no_face_test.png" width="500">
 
 
## Image app tests
 
These are small, informal tests to see how the app behaves. They are **not** an accuracy measurement. Things to keep in mind:
 
- The three "fake" images were found on Pinterest and I believe they are AI-generated as it was mentioned there. The "real" faces are from personal photos.
- Several faces come from the same photo, so they are not independent samples.
- The tests mix several factors (blur, image resolution, the age of the people, head pose), so I cannot tell which factor caused a given result.
- The Week 2 scores of model A are shown for comparison. Only the model B column comes from the current app and its screenshots.
 
| Test image | Source | My label | Model B: fake score, verdict | Model A: Deepfake score (Week 2) | Screenshots (model B) |
|---|---|---|---|---|---|
| fake_1 | Pinterest | fake (believed) | 0.977, Deepfake | 0.585 | [result](screenshots/image_app/fake_1_test.png) |
| fake_2 | Pinterest | fake (believed) | 0.028, Real | 0.248 | [result](screenshots/image_app/fake_2_test.png) |
| fake_3 | Pinterest | fake (believed) | 0.028, Real | 0.549 | [result](screenshots/image_app/fake_3_test.png) |
| group photo, faces 1 to 5 | personal photo | real | 0.023, 0.024, 0.022, 0.025, 0.024, all Real | 0.111, 0.693, 0.087, 0.240, 0.906 | [1](screenshots/image_app/multi_face_test_2.png), [2](screenshots/image_app/multi_face_test_3.png), [3](screenshots/image_app/multi_face_test_4.png), [4](screenshots/image_app/multi_face_test_5.png), [5](screenshots/image_app/multi_face_test_1.png) |
| blurry photo, face 1 | personal photo (old, low resolution, two children) | real | 0.514, Deepfake | 0.725 | [result](screenshots/image_app/blurry_test.png) |
| blurry photo, face 2 | same photo | real | 0.026, Real | 0.669 | [result](screenshots/image_app/blurry_test.png) |
| non-frontal face | personal photo (head turned down) | real | 0.035, Real | 0.826 | [result](screenshots/image_app/non_frontal_test.png) |
| room photo (no person) | personal photo | n/a | "No face detected" warning | same | [screenshot](screenshots/image_app/no_face_test.png) |
 
What I observed:
 
- **Real faces:** model B called 7 of the 8 real faces Real, most of them with more than 96% confidence. The one flagged face (blurry photo, face 1) was a near tie at 51.4%. Model A had flagged 5 of the same 8 faces in Week 2.
- **Images I believe are fake:** model B flagged one of the three, at 97.7%, and called the other two Real at about 97%, so it was confidently wrong on them. These look like complete AI-generated portraits rather than the face swaps in FaceForensics++, but I cannot confirm what kind of fake they are or how they were made.
- **Confidence:** model B's scores are very extreme (about 0.97 or 0.03 on almost every image), so a high score does not tell me how reliable a verdict is.
- **No face:** the app shows a warning and no verdict.
- With 11 images, uncertain labels and several confounds, I cannot say how often either model is right. The video evaluation above is the more careful comparison.
 
## Limitations
 
- Both classifiers were trained on still face images, and each knows only the kinds of fakes in its own training data. Fakes from other generators or editing methods may be missed. In my image tests, model B called two Pinterest images I believe are AI-generated Real at about 97% confidence.
- Quality and pose matter: small, blurry, compressed, side-on or partly hidden faces give unreliable scores (also stated in the model card of model A). With model A, all real faces in my blurry and non-frontal tests were flagged. With model B one blurry face was a near tie. I have not measured this in a controlled test.
- Video verdicts depend on the sampling interval and on how many frames have a usable face. Very short videos give only a few frames.
- The video evaluation covers one manipulation type on 20 pairs from one compressed dataset, so it says little about other fakes.
- The face detector can miss faces that are far away, and it can occasionally detect a face where there is none (I saw this on a blurry frame).
- A score is not the probability that an image or video is truly fake. It only reflects how strongly the model leans one way, and the models can be confidently wrong.
 
## Progress
 
**Week 1:** I set up a virtual environment and installed the dependencies. I used OpenCV and matplotlib to perform operations on images and videos (numpy is a dependency of OpenCV). After getting comfortable with OpenCV, I learnt about MediaPipe and took a little help from AI to figure out the MediaPipe code. I used the BlazeFace model to detect faces in a video, saved the extracted frames and the cropped faces to directories, and displayed boxes around the detected faces. I tested it on a family celebration video that is not shown here because it is personal, where the model missed faces far from the camera and once detected a face in a blurry, blank frame. WORKING: frame extraction and MediaPipe face detection and cropping, now also as a script in `src/`.
 
**Week 2:** I learnt how pre-trained models are loaded and run (Hugging Face Transformers, preprocessing, logits, softmax). I chose a pre-trained deepfake detector, wrote a classifier around it, joined it with the Week 1 face detection into one image pipeline, and built a Streamlit app that handles single faces, several faces, images with no face and unreadable files. WORKING: image deepfake detection web app.
 
**Week 3:** I extended the pipeline to videos: sample frames, take the biggest face in each frame, classify it, and average the frame scores into one score per video. I downloaded a small subset of FaceForensics++ (C23), 20 real videos and the 20 matching `Deepfakes` videos, and evaluated two models on it with a confusion matrix, ROC-AUC and a paired comparison. The second model (`hamzenium/ViT-Deepfake-Classifier`) was much better on this subset, so both apps now use it, and I took the image app screenshots again with it. I also built a Streamlit video app with an adjustable frame interval. WORKING: video deepfake detection app and evaluation.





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
