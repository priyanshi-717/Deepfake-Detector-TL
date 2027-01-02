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
| `src/check_gpu.py` | Compares GPU and CPU speed and watches the GPU temperature |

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

**Optional: use an NVIDIA GPU.** Week 1 does not need it. This build needs a driver that supports CUDA 13.2 or newer (`nvidia-smi` shows the version).

```bash
pip install torch==2.15.0+cu132 torchvision==0.29.1+cu132 --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
python src/check_gpu.py
```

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

---

# Week 2: Image Deepfake Detector (MVP)

**By:** Gunakala Piyoosh Pranav (24114038)

```
Input image → Face detection → Face cropping → Preprocessing → Deepfake classifier → Real / Fake scores
```

## The model

[`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) (Apache-2.0)

| | |
|---|---|
| Architecture | ViT-B/16 (`ViTForImageClassification`), 86 million weights, started from `google/vit-base-patch16-224-in21k` |
| Trained on | [deepfake and real images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images): 190,000 face crops (256 × 256) made from [OpenForensics](https://zenodo.org/record/5528418), real photos with faces swapped or edited |
| Input | RGB, resized to 224 × 224, normalised with mean 0.5 and std 0.5 (the model's own processor does this) |
| Output | 2 logits; softmax turns them into probabilities. `0 = Real`, `1 = Fake` |
| Card's warning | the data is about 3 years old; newer generators may fool it |

**Why this one.** It learned from **face crops**, which is what our Week 1 pipeline produces. It has clear Real/Fake labels and loads with standard Transformers code. I also compared four other popular deepfake models on the Hub:

| Model | Why not |
|---|---|
| `prithivMLmods/Deep-Fake-Detector-v2-Model` | training data not named; only 9% right on OpenForensics faces, so its labels may be reversed |
| `Wvolf/ViT_Deepfake_Detection` | no data source on the card; answers almost identical to dima806 |
| `buildborderless/CommunityForensics-DeepfakeDet-ViT` | trained on whole AI-generated images, not faces; one output only |
| `KoreaPeter/ms-eff-gcvit-*-ff-plus-plus` | access restricted, needs custom code |

The accuracy on each card (92-99%) comes from the author's own test set, so I did not use it to choose.

## The most important finding: crop size

With Week 1's crop (box + 50%), the model called almost every **real** face **fake**. The training pictures show much more around the face: the picture is about **2.4 times** the face box. Matching that fixed it.

Tested on 166 pictures from the training dataset (so only good for comparing crops, not for measuring accuracy):

| Input given to the model | Right | Real faces called real | Fake faces called fake |
|---|---|---|---|
| Whole picture, as in training | 99% | 99% | 99% |
| Crop, margin 0.5 (Week 1) | 75% | 37% | 100% |
| Crop, margin 1.0 | 91% | 78% | 100% |
| **Crop, margin 1.4 (used now)** | **99%** | **97%** | **100%** |

So `src/detector.py` uses `CROP_MARGIN = 1.4`. The details are in `notebooks/week2_classifier.ipynb`, Part D.

## How it works

1. **Read the image** (`read_image`): Pillow opens it, turns phone photos upright, converts to RGB, and shrinks very large photos to at most 1600 px. A file that is not an image raises a clear error.
2. **Find faces** (`detect_faces`, Week 1): BlazeFace with overlapping tiles.
3. **Crop** (`model_crop`): Week 1's square crop with margin 1.4.
4. **Classify** (`DeepfakeClassifier.predict`): processor → ViT → logits → softmax, all faces in one batch, on the GPU if there is one.
5. **Decide** (`verdict`): **AI-Manipulated** if P(fake) ≥ 0.5, otherwise **Real**. Both probabilities are shown.
6. **No face:** the app says so and skips the model. **Several faces:** each one is classified and shown separately, numbered from left to right.

## Files added in Week 2

| File | Purpose |
|---|---|
| `app.py` | Streamlit web app |
| `src/detector.py` | Image → faces → Real/Fake scores; also a command-line tool |
| `src/test_examples.py` | Collects 61 labelled test pictures and saves every prediction |
| `notebooks/week2_classifier.ipynb` | Model choice, inference step by step, the crop experiment, observations, explained cell by cell |
| `results/week2_test_examples.csv` | Every test prediction |
| `src/face_pipeline.py` | `crop_face` now takes a `margin` (default unchanged) |

## How to run

```bash
pip install -r requirements.txt
python src/download_assets.py          # face model + Week 1 videos, if not done yet
streamlit run app.py                   # opens http://localhost:8501
```

The first start downloads the classifier (about 340 MB) and can take a minute or two. After that it is fast.

From the command line:

```bash
python src/detector.py photo.jpg another.png --save outputs/week2
python src/test_examples.py            # downloads about 300 MB of test pictures the first time
```

## Screenshots

**A fake from the training dataset: two faces, both caught**

![Two fake faces](screenshots/week2_fake_two_faces.jpg)

**A real face**

![Real face](screenshots/week2_real_face.jpg)

**Several people in one frame (Week 1 video)**

![Several faces](screenshots/week2_several_faces.jpg)

**No face, and a file that is not an image**

![No face](screenshots/week2_no_face.jpg)
![Invalid file](screenshots/week2_invalid_file.jpg)

**A mistake: a real woman from the Week 1 video called fake with 99.6% confidence**

![Real face called fake](screenshots/week2_wrong_real_called_fake.jpg)

## Test examples

`src/test_examples.py` ran the full pipeline on 61 pictures in three groups. This is far too few to measure accuracy. It only shows where the model seems to work and where it does not.

| Group | What it is | Faces | Right |
|---|---|---|---|
| OpenForensics, real | from the model's own dataset (it may have seen them) | 13 | 11 |
| OpenForensics, fake | same | 12 | 12 |
| StyleGAN, real | FFHQ photos ([140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces)) | 10 | 4 |
| StyleGAN, fake | StyleGAN-generated faces, a kind of fake it never saw | 10 | 7 |
| Week 1 videos, real | one frame every 10 s; the 7 walking-video frames had no face | 14 | 7 |

## Observations

- **Good on its own kind of picture.** On OpenForensics faces it was right 23 times out of 25, but these may be pictures it was trained on.
- **About a coin toss on anything new.** StyleGAN fakes and FFHQ photos: 11 of 20 right.
- **Real webcam faces are often called fake.** Half of the real head-pose frames were called fake. The same woman flips between Real (27% fake) and AI-Manipulated (100% fake) 50 seconds apart.
- **High confidence does not mean correct.** Most wrong answers were 90-99% confident.
- **Preprocessing mattered most.** The wrong crop size turned a working model into one that called real faces fake.
- **For Week 3:** combine scores from many video frames instead of trusting one, and compare models on a proper benchmark before trusting any of them.

## Limits

- One model, trained on one dataset. It does not generalise to new generators or to ordinary webcam footage.
- The 0.5 threshold was not tuned.
- Far-away faces are still missed by the face detector (Week 1).

Credits: [OpenForensics](https://zenodo.org/record/5528418) (CC BY 4.0) faces in the screenshots and notebook; [140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces) for test pictures (kept out of the repository); Week 1 sample videos as above.

---

# Improved model: fine-tuned on varied fakes

The Week 2 model (dima806) is weak on fakes it was not trained on, so I fine-tuned a second model and the app now uses it. The Week 2 section above, its notebook and its screenshots describe the first version.

**Base model:** [`buildborderless/CommunityForensics-DeepfakeDet-ViT`](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) (ViT-Small, MIT), fine-tuned on an RTX 4050 laptop GPU.

**Trained model:** [`PIYOOSH29/deepfake-face-detector`](https://huggingface.co/PIYOOSH29/deepfake-face-detector). The app downloads it (about 84 MB) when `models/final` is missing.

## Results

Same test faces for both models. Every kind of face counts equally. "Balanced" is the average of real-correct and fake-correct at threshold 0.5.

| | dima806 | Fine-tuned |
|---|---|---|
| **Balanced accuracy** | 57.6% | **92.8%** |
| Real faces called real | 79.6% | **90.6%** |
| Fakes caught | 35.6% | **95.0%** |
| AUC | 0.70 | **0.98** |
| Newer face swaps (InsightFace) | 5% | **89%** |
| Inpainting / text-to-image / StyleGAN fakes | 8% / 9% / 56% | **96% / 99% / 98%** |
| OpenForensics fakes (dima806's own training data) | **100%** | 93% |
| LFW real photos (never trained on) | **92%** | 89% |
| Webcam video, real (never trained on) | 46% | **87%** |

**A new face-swap tool.** A separate model that never trained on the InsightFace swaps still caught 73% of them. This is one tool, and it saw other fakes from the same dataset, so new tools may do worse.

**Small faces.** When faces are shrunk to about 33 pixels, balanced accuracy drops to 80.5%.

## How it was trained

- **Data:** 23,839 faces from the sources below. 70% train, 10% validation, 20% test. DeepFakeFace is split by person, the others by picture. LFW and the two Week 1 videos were never trained on.
- **Self-blended images** ([Shiohara and Yamasaki, CVPR 2022](https://arxiv.org/abs/2204.08376)): a real face is changed slightly and blended back onto itself, which leaves the same edges as a face swap.
- **Same picture damage on real and fake faces** (blur, low resolution, noise, JPEG), so picture quality cannot give the answer away.
- **Same crop, size and JPEG quality** for every picture, in training and in the app.

| Source | Real | Fake |
|---|---|---|
| [OpenForensics copy](https://huggingface.co/datasets/Hemg/deepfake-and-real-images) | yes | swapped or edited faces |
| [140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces) | FFHQ | StyleGAN |
| [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace) | IMDB-WIKI | InsightFace swaps, inpainting, text-to-image |
| [FairFace](https://huggingface.co/datasets/HuggingFaceM4/FairFace) | yes | |
| [LFW](https://huggingface.co/datasets/bitmind/lfw) (test only) | yes | |

Some of these allow only non-commercial use or have unclear terms. This is a student research project, and no dataset pictures are uploaded apart from the credited examples above.

## "Not sure"

The app does not force an answer when:
- the Fake score is between 19% and 81% (limits chosen on validation faces), or
- the face box is smaller than 64 pixels.

With the score rule alone, the model answers for 86% of the normal-size test faces and is right on 96% of those.

## What I tried first

A linear model or XGBoost on top of the two frozen models reached about 91% on familiar fakes, but only 40-78% when a whole dataset was left out of training. Fine-tuning with self-blended images was the better direction.

## Limits

- 6 of 30 real corridor faces are still called AI-Manipulated, 15 are Not sure and 9 are right. The 64-pixel rule was added after looking at this video, so it is not an independent test of that rule.
- New kinds of fakes, heavy compression and faces turned fully sideways can still fool it.
- The webcam result comes from one woman in one video.
- `results/week3_test_examples.csv` may contain pictures the model trained on. Use the table above instead.

## How to run

The trained model (87 MB) is not in this repository. Without it the app uses dima806. To make it yourself (needs an NVIDIA GPU, about 30 minutes):

```bash
pip install -r requirements.txt
python src/collect_faces.py openforensics stylegan fairface lfw webcam dff:wiki dff:insight dff:inpainting dff:text2img
python src/finetune.py --name full
python src/finetune.py --name final --start-from full --smallest 0.12 --steps 750 --rate 1.5e-5
python src/compare_models.py full final
streamlit run app.py
```

| File | Purpose |
|---|---|
| `src/collect_faces.py` | Downloads and crops the faces |
| `src/finetune.py` | Self-blending, training and testing |
| `src/compare_models.py` | Compares models, small faces, "Not sure" limits |
| `src/build_face_set.py`, `src/train_ensemble.py` | The first experiment with XGBoost and a linear model |
| `results/week3_*.json` | All measured numbers |
