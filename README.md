# Deepfake Detector

A web app that takes an image or a short video, finds every face, and estimates whether each
face is **real or AI-manipulated**, with a confidence score and an "uncertain" warning for
borderline cases. It runs on **a Vision Transformer I fine-tuned myself**.

- **Live app:** https://drishya-deepfake-detector.streamlit.app/
- **My model on Hugging Face:** [drishyabhandula/deepfake-detector-vit-v1](https://huggingface.co/drishyabhandula/deepfake-detector-vit-v1)

![App screenshot](docs/app_screenshot.png)


---

## How it works

```
Image or video
   │
   ▼
[1] Frame sampling      videos: N frames spread evenly across the clip (OpenCV)
   │
   ▼
[2] Face detection      MediaPipe BlazeFace finds every face
   │
   ▼
[3] Face cropping       square crop with 20% margin, resized to 224×224
   │
   ▼
[4] Classification      my fine-tuned ViT → probability that the face is fake
   │
   ▼
[5] Verdict             ≤40% likely real · ≥60% likely fake · in between uncertain
                        videos: the frame scores are averaged, with a per-frame chart
```

- **Why crop faces?** The model was trained on faces. In a full photo, the face is a small part
  of the image and fine details (where deepfake traces are) get lost when resizing.
- **Why a 20% margin?** Manipulation traces often sit at the edges of the face (jaw, hairline).
- **Why an uncertain zone?** Scores near 50% mean the model isn't sure; showing "Uncertain" is more
  honest than a confident-looking wrong answer.
- **Why average video frames?** Single frames can fool the model; averages across many frames are
  much more reliable.

## Results

I first tested two public Hugging Face deepfake models on my own **in-the-wild test set**
(60 faces: 33 real, 27 fake). The real faces are ordinary photos (selfies, family, friends,
video frames, group photos). The fakes come from thispersondoesnotexist.com and a prompt-based
AI image generator. None of these images were used for training.

| Model | Accuracy | Real faces correctly passed | Fakes caught |
|---|---|---|---|
| Always answer "real" (baseline) | 55.0% | 100% | 0% |
| dima806/deepfake_vs_real_image_detection | 53.3% | 21.2% (7/33) | 92.6% (25/27) |
| prithivMLmods/Deep-Fake-Detector-v2-Model | 26.7% | 39.4% (13/33) | 11.1% (3/27) |
| **My fine-tuned model (v1)** | **73.3%** | **87.9% (29/33)** | **55.6% (15/27)** |

With only 60 test faces, the margin of error is about ±11%.

Confusion matrices:
[dima806](results/confusion_dima806_deepfake_vs_real_image_detection.png) ·
[prithivMLmods](results/confusion_prithivMLmods_Deep-Fake-Detector-v2-Model.png) ·
[my model](results/confusion_data_models_vit-deepfake-v1.png)

### What I found
- **Both public models failed on ordinary photos**, despite claiming over 90–99% accuracy on their
  own test data. One flagged 79% of real people as fake at ~99% confidence; the other performed
  worse than chance. Their training data was too narrow (**domain shift**), and they learned
  shortcuts instead of real deepfake traces.
- I ruled out image quality as the cause: compressing, blurring or downscaling a real photo did not
  change model 1's verdict (`src/quality_test.py`).
- **Confidence is not correctness.** Wrong preprocessing made a model *more* confident, and the
  public models were 99% sure while being wrong.
- **My model's main improvement is fairness to real people** (88% of real faces passed vs 21–39%).
- **Its main weakness:** it misses about half of fakes from generators it never saw in training,
  including newer StyleGAN versions and modern prompt-based generators.

## Fine-tuning

Notebook: [`notebooks/finetune.ipynb`](notebooks/finetune.ipynb) (Google Colab, T4 GPU)

- **Base model:** `google/vit-base-patch16-224-in21k` (general ViT, no deepfake training)
- **Training data:** 4,000 faces, balanced, all cropped with the same code the app uses
  (`src/face_crop.py`) so training and app inputs match

| Class | Source | Faces |
|---|---|---|
| Real | FFHQ (via the 140k Real and Fake Faces dataset) | 1,500 |
| Real | IMDB-WIKI (via DeepFakeFace) | 500 |
| Fake | StyleGAN (140k dataset) | 500 |
| Fake | Stable Diffusion 1.5 text-to-image (DeepFakeFace) | 600 |
| Fake | Stable Diffusion inpainting (DeepFakeFace) | 450 |
| Fake | InsightFace face swaps (DeepFakeFace) | 450 |

- IMDB-WIKI **reals** were included because all DeepFakeFace fakes are made from IMDB-WIKI photos;
  without them, "IMDB-WIKI style" could become a shortcut for "fake".
- **Augmentation:** random crop, flip, colour jitter, random JPEG compression and blur, so image
  quality cannot act as a real/fake clue.
- **Training:** 4 epochs, learning rate 2e-5, batch size 32, fp16, about 4 minutes.
  Validation accuracy (600 held-out faces from the training sources): 85.2%.

## Limitations
- Misses many fakes from generators not represented in training. New generators keep appearing,
  so any detector trained on today's fakes will miss some of tomorrow's.
- Small in-the-wild test set (60 faces), so the accuracy has a wide margin of error.
- Works on faces only; it does not detect manipulated backgrounds, audio, or lip-sync deepfakes.

## Project structure

```
app.py                  Streamlit web app (image + video tabs)
src/
  face_crop.py          MediaPipe face detection and square cropping
  detector.py           load a model, predict real/fake for a face
  extract_frames.py     sample frames evenly from a video
  evaluate.py           accuracy + confusion matrix on a labelled test set
  quality_test.py       does compression/blur change the verdict?
  classify_image.py     Week 1: pretrained ResNet-18 on ImageNet classes
  explore_image.py      Week 1: images as arrays and tensors
  check_model.py        checks a saved model loads all its weights
  upload_model.py       publishes the model to Hugging Face
notebooks/              Colab notebooks (GPU check, fine-tuning)
results/                confusion matrices
notes.md                full testing and evaluation notes
```

## Run it locally

Requires Python 3.10–3.12.

```bash
git clone -b feature/25115053-Drishya https://github.com/katie1401/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
python -m venv venv
source venv/Scripts/activate      # Windows (Git Bash). macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The face detector model and my deepfake model are downloaded automatically on first run.

To evaluate models on your own labelled images, put them in `data/test_wild/real/` and
`data/test_wild/fake/`, then run `python src/evaluate.py`.

## Deployment notes
Deployed on Streamlit Community Cloud. Problems solved along the way:
- the face detector model isn't in the repo → downloaded automatically at startup
- OpenCV and MediaPipe need Linux system libraries → `packages.txt` (libgl1, libglib2.0-0, libegl1, libgles2)
- CPU-only PyTorch via `--extra-index-url` in `requirements.txt` (the server has no GPU)

## Tech stack
Python · OpenCV · MediaPipe · PyTorch · Hugging Face Transformers · Streamlit · Google Colab

## Credits
- Face detection: [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)
- Base model: [google/vit-base-patch16-224-in21k](https://huggingface.co/google/vit-base-patch16-224-in21k)
- Datasets: [140k Real and Fake Faces](https://huggingface.co/datasets/TheKernel01/140k-Real-and-Fake-Faces)
  (real faces from NVIDIA's FFHQ), [DeepFakeFace](https://huggingface.co/datasets/OpenRL/DeepFakeFace):
  > Song, H., et al. (2023). *Robustness and Generalizability of Deepfake Detection: A Study with
  > Diffusion Models.* arXiv:2309.02218.
- Compared models: [dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection),
  [prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)

FFHQ is licensed for non-commercial use only, so this project and model are for educational and
research use.

## Author
Drishya · Enrollment no. 25115053 · Deepfake Detector project