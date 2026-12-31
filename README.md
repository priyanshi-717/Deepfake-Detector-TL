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

## Week 1 Implementation — CV Foundations & Face Extraction

### Overview
Built the end-to-end computer vision preprocessing pipeline (`week1/week1_pipeline.ipynb`):

`Input Video → Frame Extraction (1 FPS) → MediaPipe Face Detection → Bounding Box Visualization → Cropped Face Storage`

### Key Components
1. **Image & Tensor Foundations:** Loaded images with OpenCV, converted color spaces (`BGR` to `RGB`), resized images to `224×224`, performed center cropping, and converted NumPy arrays into normalized PyTorch tensors (`[3, 224, 224]`).
2. **Video Frame Extraction:** Used `cv2.VideoCapture` to read video FPS/frame counts and extract frames at a 1-second interval into `data/extracted_frames/`.
3. **Face Detection & Cropping:** Used MediaPipe's `FaceDetector` (`blaze_face_short_range`) to detect facial bounding boxes, clamp coordinates safely within image bounds, skip frames with zero detections, save annotated previews, and export cropped faces to `data/cropped_faces/`.

### Libraries Used
- **OpenCV (`cv2`):** Image I/O, BGR↔RGB conversion, resizing, video decoding, and bounding-box drawing.
- **MediaPipe (`mediapipe`):** Real-time face detection (`BlazeFace`).
- **PyTorch (`torch`):** Converting image arrays into normalized `(C, H, W)` tensors.
- **NumPy & Matplotlib:** Array slicing/cropping and visual verification.

### How to Run
1. Open `week1/week1_pipeline.ipynb` in Google Colab.
2. The sample image and video are already in week1/samples/. The first cell clones this repo, so no upload is needed.
3. Run all cells sequentially (`Runtime → Run all`) to generate extracted frames, annotated bounding-box previews, and cropped face images.

### Sample Outputs
Annotated frames (green box = detected face) and cropped faces:

![annotated](week1/outputs/annotated/annotated_frame_0000.jpg)
![face](week1/outputs/faces/frame_0000_face_0.jpg)

### Experiment: frame sampling
- 1 frame per second: 14 frames
- 1 frame every 10 frames: 33 frames

### Limitations
- BlazeFace short-range works best for faces within about 2 m. Small or distant faces may be missed.
- Frames with no detected face are skipped.

---
## Week 2: Pre-trained Deepfake Detection and Streamlit App

### Model used
- **Face detector:** MediaPipe BlazeFace (short range), reused from Week 1.
- **Classifier:** [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection), a Vision Transformer (ViT-base) with two labels, `Real` and `Fake`. The model's processor resizes each crop to 224x224, and softmax turns its logits into probabilities.
- The model looked unreliable on my photos (see Observations). The model is set in one place (`CLASSIFIER_ID` in `week2/pipeline.py`).

### Why I chose this model
- It solves the same Real vs Fake problem the assignment asks for, and its model card describes it as a face-image classifier, which matches our face crops.
- It loads in a few lines with Hugging Face `transformers`, has an open license (Apache-2.0), and its model card openly warns that the training data is about 3 years old.
- I did not choose it for accuracy. The card reports about 99.3% on the author's own data, which I have not verified and which my tests did not match.
- I also tried `prithivMLmods/Deep-Fake-Detector-v2-Model` on 2 images. It was wrong or borderline on both, so I kept the first model.

### Pipeline
Image → MediaPipe face detection → face crop (20% margin) → ViT classifier → Real/Fake probabilities

1. The image is rotated using its EXIF data and converted to RGB.
2. MediaPipe finds every face. It also searches overlapping tiles so small faces in group photos are found, and it ignores weak detections (confidence below 0.75, adjustable in the app sidebar) and faces under 40 px.
3. Each face is cropped with a 20% margin and classified.
4. The app shows a verdict ("Real" or "AI-Manipulated") and both scores for each face.
5. No face shows a warning, several faces each get their own result, and an invalid file shows an error instead of crashing.

### Files
- `week2/pipeline.py`: detection, cropping and classification
- `week2/app.py`: Streamlit app
- `week2/week2_inference.ipynb`: step-by-step notebook with my experiments
- `week2/test_images/`, `week2/screenshots/`: test inputs and screenshots

### Setup and how to run
```bash
pip install -r requirements.txt
streamlit run week2/app.py
```
In Google Colab, open `week2/week2_inference.ipynb`, run the cells in order and open the tunnel link from the last cell. The experiment cells near the end use photos that are not in the repo, so only their saved outputs are shown.

### Screenshots
![Real face](week2/screenshots/real_face.png)
![Fake face](week2/screenshots/fake_face.png)
![Multiple faces](week2/screenshots/multiple_faces.png)
![No face detected](week2/screenshots/no_face.png)
![Invalid file](week2/screenshots/invalid_file.png)

### Test examples and observations
| Image | What it really is | Result | Real % / Fake % |
|---|---|---|---|
| `real_face.png` | Real camera photo | Real (correct) | 94.0 / 6.0 |
| `fake_face.png` | AI-generated face | AI-Manipulated (correct) | 0.1 / 99.9 |
| `group.jpg` | Group photo of real people | 8 faces found, 7 labelled Fake (wrong) | Fake 63% to 100% |
| `no_face.png` | Image with no person | "No face detected" warning | - |
| `invalid_file.png` | Text file renamed to `.png` | Error message, no crash | - |

Observations (small samples, so no accuracy claim):
- On the group photo all 8 faces were found (crops 183 to 506 px) but 7 were labelled Fake, so the weakness is in the classifier, not in detection.
- The crop margin changes the result a lot: the same real face scored Fake 98.6% at margin 0.0, 6% at 0.2 and 0.7% at 0.4. I kept 0.2.
- Margin sweep on 14 real and 7 AI faces: real faces flagged Fake were 13, 13, 8, 5, 4 at margins 0.0, 0.2, 0.4, 0.6, 0.8, and AI faces were 7, 7, 5, 2, 2. No margin separated the two groups well.
- Shrinking a real face from 317 px to 60 px did not push it towards Fake. JPEG quality 20 raised Fake from 6% to 38%, though it stayed Real.
- The second model gave Fake 55.3% on the real face and 13.6% on the AI face, so it was wrong or borderline on both. The first model gave 6% and 99.9%.
- Overall, this model often labels real faces as Fake on my photos. I documented this instead of tuning until the numbers looked good.

### Limitations
- The classifier often labels real photos as Fake, and its result depends strongly on the crop.
- It mainly detects AI-generated faces, may miss face swaps, and its training data is a few years old.
- A high confidence score is not proof of a correct prediction.
- The face detector can report false faces (hands, objects), so the sidebar slider matters. Large photos take a few seconds.
- My test set is tiny, so I make no claim about accuracy.

---

## Week 3: Video Analysis and Model Comparison

### What I built
`week3/video_pipeline.py` extends the Week 2 pipeline to videos: take N sampled frames, run face detection and classification on each frame, and average the Fake probability over the frames to give one verdict per video (Fake if the mean is 0.5 or higher). If no face is detected in a frame, the whole frame is classified instead, because the dataset frames are already tight face crops. The evaluation is in `week3/week3_evaluation.ipynb`.

### Test data
- **Dataset:** [`terrich1/ff-images-dataset`](https://huggingface.co/datasets/terrich1/ff-images-dataset), a Hugging Face copy of FaceForensics++ stored as 224x224 face frames grouped by `video_id`. License: cc-by-nc-4.0. It is not stored in this repo.
- **Subset used (from the test split):** 10 real videos (`original`) and 10 fake videos (5 `Deepfakes`, 5 `FaceSwap`), 16 frames each, which is 320 frames. In 16 of those frames no face was detected, so the whole image was classified.
- **Note:** this dataset contains frames saved as images, not original video files, so each `video_id` is treated as one video.

### Results
Rows are the true class and columns the predicted class (16 frames per video).

| Model | Real → Real | Real → Fake | Fake → Real | Fake → Fake |
|---|---|---|---|---|
| `dima806/deepfake_vs_real_image_detection` (model 1, used in the app) | 0 | 10 | 2 | 8 |
| `king1oo1/deepfake-model` (model 2) | 3 | 7 | 0 | 10 |

![Confusion matrices](week3/results/model_comparison.png)
![Fake score per video](week3/results/scores_per_video.png)
![Fake score over frames](week3/results/fake_score_over_frames.png)
![Videos the model got wrong](week3/results/wrong_examples.png)

**Number of frames per video (model 1):**

| Frames | Real → Real | Real → Fake | Fake → Real | Fake → Fake |
|---|---|---|---|---|
| 4 | 0 | 10 | 1 | 9 |
| 8 | 0 | 10 | 1 | 9 |
| 16 | 0 | 10 | 2 | 8 |

### Observations
- Model 1 labelled all 10 real videos as Fake, at every frame count. It found most fake videos, but only because it says Fake for almost everything.
- Its mean Fake score was 0.92 for real videos and 0.87 for fake videos. The AUC of these scores is 0.53, about chance, so on my 20 videos the scores do not separate real from fake.
- Using more frames did not help. Averaging over frames only smooths a score that is already biased towards Fake.
- Model 2 did better on this set (13 of 20 videos correct, against 8 of 20 for model 1), but it also labelled 7 of 10 real videos as Fake.
- A likely reason for both is a mismatch between these compressed FaceForensics++ face frames and the images the models were trained on. I did not test this.
- These results match what I saw in Week 2 on my own photos, where model 1 labelled most real faces as Fake.

### Limitations
- Only 20 videos from one dataset, so these numbers are rough and I make no claim about the models' real accuracy.
- Frames come from a Hugging Face copy of FaceForensics++, not the original videos, and the frames are already cropped.
- I did not tune any threshold on this data, because that would give misleading numbers.
- The app still uses model 1. Switching to model 2 is a one-line change (`CLASSIFIER_ID` in `week2/pipeline.py`), but I have not made it because neither model is reliable and the mentors have not replied about the model.

### Files
- `week3/video_pipeline.py`: video-level pipeline
- `week3/week3_evaluation.ipynb`: the evaluation notebook
- `week3/results/`: confusion matrices and plots
