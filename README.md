# Deepfake Detector: MTCNN face crops + fine-tuned Vision Transformer

**Author:** Amlan Aryan · branch `feature/25117024-AmlanAryan`

This branch contains my image-level deepfake detector: every image goes through face detection (MTCNN), the face is cropped, and a pretrained Vision Transformer (ViT-B/16) fine-tuned on those crops predicts **Real** or **Fake**.

Cross-dataset tests showed that no single model catches every kind of fake, so the final image pipeline combines **two detectors**: my fine-tuned ViT (for edited and swapped faces) and the pretrained Hugging Face model **CommunityForensics** (for fully AI-generated faces). See [Cross-dataset tests and detector choice](#cross-dataset-tests-and-detector-choice).

The pipeline runs in a **Streamlit web app** (`app.py`): upload a photo and get a Real / AI-Manipulated verdict with confidence scores for every face. See [Web app](#web-app-week-2).

## Results so far

| | Run 1 (Colab) | Run 2 (Kaggle) |
|---|---|---|
| **Test accuracy** | 0.777 | **0.947** |
| **Test ROC-AUC** | 0.872 | **0.994** |
| Real faces called Fake (false alarms) | 1,633 / 4,909 | 484 / 4,909 |
| Fakes missed | 622 / 5,215 | 58 / 5,215 |
| Best validation accuracy / AUC | 0.889 / 0.956 | 0.989 / 0.999 |

The test set was used only once per final model, with the checkpoint chosen by validation AUC.

## Dataset

[Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) (Kaggle), 256x256 JPEGs, already split into Train / Validation / Test. The dataset is **not** included in this repository.

| Split | Real | Fake | Faces kept after MTCNN |
|---|---|---|---|
| Train | 70,001 | 70,001 | 138,623 (1.0% had no face) |
| Validation | 19,787 | 19,641 | 38,473 (2.4% had no face) |
| Test | 5,413 | 5,492 | 10,124 (7.2% had no face) |

Labels follow `torchvision.datasets.ImageFolder` order: **Fake = 0, Real = 1**.

## Pipeline

1. **Face detection and cropping** (`facenet-pytorch` MTCNN, run once offline)
   - detect all faces, keep detections with confidence > 0.9;
   - keep the face **closest to the image centre** (the default MTCNN crop sometimes picked a person at the edge and stretched the crop);
   - cut a **square** box around it with a 30% margin, then resize to 224x224, so faces are never stretched;
   - images with no face (3,115 of 190,335, 1.6%) are skipped.
2. **Model:** `timm` `vit_base_patch16_224.augreg2_in21k_ft_in1k` (ImageNet-21k pretrained, ImageNet-1k fine-tuned), new 2-class head, all layers fine-tuned. Normalisation (mean/std 0.5) is taken from the model's own timm config.
3. **Training:** cross-entropy loss, mixed precision (fp16 autocast + GradScaler) on a Tesla T4, batch size 64, OneCycleLR (5% warm-up, then cosine decay). The best epoch is selected by **validation AUC**.
4. **Evaluation:** accuracy, ROC-AUC on P(real), per-class precision/recall, confusion matrix.

## Experiments

### Run 1 (Colab): baseline
- 5 epochs, learning rate 3e-5, `torch.optim.Adam` with `weight_decay=0.05`
- augmentation: `RandomResizedCrop(224, scale=(0.8, 1.0))` + horizontal flip
- Validation looked fine (acc 0.889), but **test accuracy dropped to 0.777**. Most errors were real faces called fake.

**Why the gap?** MTCNN found no face in 7.2% of test images vs 1.0% of training images. Looking at the misclassified real test faces showed they are heavily **degraded**: colour noise, pixelation, blur, compression and odd colours. The clean training faces never showed the model that real photos can look like that.

### Run 2 (Kaggle): robustness augmentation + longer training
- 10 epochs, learning rate 5e-5, `torch.optim.AdamW` (decoupled weight decay 0.05)
- augmentation (torchvision v2), each applied to only part of the images, so most stay clean:
  colour jitter (p=0.2), grayscale (p=0.05), Gaussian blur (p=0.2), pixelation by down/up-sampling (p=0.2), JPEG compression with quality 20-90 (p=0.2), Gaussian noise (p=0.2)
- validation and test use no augmentation

| Epoch | Train loss | Val acc | Val AUC |
|---|---|---|---|
| 1 | 0.1566 | 0.9682 | 0.9966 |
| 2 | 0.0850 | 0.9731 | 0.9964 |
| 3 | 0.0752 | 0.9792 | 0.9974 |
| 4 | 0.0639 | 0.9784 | 0.9976 |
| 5 | 0.0544 | 0.9849 | 0.9984 |
| 6 | 0.0441 | 0.9857 | 0.9987 |
| 7 | 0.0346 | 0.9877 | 0.9987 |
| 8 | 0.0257 | 0.9889 | 0.9987 (best, used for test) |
| 9 | 0.0195 | 0.9888 | 0.9987 |
| 10 | 0.0165 | 0.9892 | 0.9987 |

**Run 2 test results**

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Fake | 0.9142 | 0.9889 | 0.9501 | 5,215 |
| Real | 0.9871 | 0.9014 | 0.9423 | 4,909 |
| **Accuracy** | | | **0.9465** | 10,124 |

Confusion matrix (rows = true class, columns = predicted): Fake → [5157 Fake, 58 Real], Real → [484 Fake, 4425 Real].

![Run 2 confusion matrix](results/confusion_matrix_run2.png)

### Notes on honesty and limitations
- Run 2 changed several things at once (optimizer Adam → AdamW, augmentation, more epochs, higher learning rate), so the improvement cannot be credited to the augmentation alone.
- The augmentation types were chosen **after** inspecting run 1's test errors. No test image was used for training, but this is still a design decision informed by the test set, so the run 2 test score may be slightly optimistic.
- The remaining weakness is the same kind of error: **real faces called fake** (Real recall 0.90 vs Fake recall 0.99), mostly on degraded real photos.

## Cross-dataset tests and detector choice

A high score on one test set does not mean a model works on any uploaded photo. So I tested my run 2 model, and three pretrained deepfake detectors from Hugging Face, on **two different test sets**:

- **Week 1 test set**: the test split above (edited and face-swapped images), 10,124 MTCNN face crops.
- **140k Real and Fake Faces** ([Kaggle, xhlulu](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces)), test split: 10,000 real photos (Flickr-Faces-HQ) and 10,000 faces generated from scratch by StyleGAN. Cropped with exactly the same MTCNN settings as the training data; MTCNN found no face in 9 real and 2 fake images, leaving 19,989 faces. This dataset was **only used for testing**, never for training.

The Hugging Face models were loaded with `AutoImageProcessor` and `AutoModelForImageClassification`, so each one gets its own preprocessing (input size, mean and std). The probability of "real" is looked up by label name, because the models order their labels differently.

| Model | Week 1 test (acc / AUC) | 140k StyleGAN (acc / AUC) |
|---|---|---|
| My fine-tuned ViT-B/16 (run 2) | **0.947 / 0.994** | 0.498 / 0.524 |
| [buildborderless/CommunityForensics-DeepfakeDet-ViT](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) | 0.495 / 0.594 | **0.968 / 0.998** |
| [prithivMLmods/Deep-Fake-Detector-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-Model) | 0.508 / 0.508 | 0.809 / 0.938 |
| [dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection) | not tested (see below) | 0.556 / 0.599 |
| **My ViT + CommunityForensics combined** | **0.944 / 0.994** | **0.932 / 0.987** |

### Why the models fail on the other dataset

Each detector learned the traces of the fakes it was trained on, not "fakeness" in general. This is a well-known weakness of deepfake detectors. My interpretation of the results:

- **My ViT** was trained on edited and swapped faces, where only the face area is changed. These fakes leave marks such as blending edges and colour mismatches. StyleGAN faces are generated as a whole, have no such seams, and are clean, high-quality photos, so to my model they look real: it calls 9,262 of 9,998 StyleGAN fakes "Real". An AUC of 0.52 means its scores do not separate the two classes at all, so a different cut-off would not help.
- **CommunityForensics** (ViT-Small, 384 px) was trained on about 2.7 million fully generated images from 4,803 different generators ([paper, CVPR 2025](https://arxiv.org/abs/2411.04125)). It looks for generator traces in the whole image. In the Week 1 data, most of each image is a real photo and the images are also degraded (noise, pixelation, compression), which wipes out such traces. It misses 5,082 of the 5,215 Week 1 fakes.
- **prithivMLmods** (SigLIP, 512 px) ranks StyleGAN faces reasonably well (AUC 0.94) but misses a third of them at the 0.5 cut-off, and is at chance level on the Week 1 data.
- **dima806** (ViT-Base) states a 99.3% accuracy, but its [training notebook](https://www.kaggle.com/code/dima806/deepfake-vs-real-faces-detection-vit) uses data from "deepfake and real images", very likely the same dataset as my Week 1 data. Its score on my Week 1 test set would therefore not be a fair test, so I did not report it. On StyleGAN faces it is close to chance.

### Why I use two detectors

My ViT catches edited and swapped faces, CommunityForensics catches fully generated faces, and neither catches both. So the pipeline runs **both** on every face and uses the rule: **fake if either detector's probability of fake is at least 0.5** (the higher of the two scores is the combined fake score).

| Both detectors combined | Fakes caught | Real faces called fake |
|---|---|---|
| Week 1 test set | 5,160 / 5,215 (98.9%) | 511 / 4,909 (10.4%) |
| 140k test set | 9,954 / 9,998 (99.6%) | 1,311 / 9,991 (13.1%) |

Almost no fake gets through, but the false alarms of both models add up: **10-13% of real faces are flagged as fake**. This is the main weakness of the combined detector.

### Limitations
- Each "winning" detector was tested on the kind of fake it was trained on (CommunityForensics most likely saw StyleGAN among its 4,803 generators), so both high scores are optimistic for random uploads. Neither has been tested on a third, unseen kind of fake (for example diffusion-generated faces or other face-swap methods).
- The 0.5 cut-off has not been tuned. Tuning it on the **validation** sets (not the test sets) could reduce the false alarms.
- A handful of example images (notebook 04) is a demo, not a measure of accuracy. The numbers above are the measured ones.

## Image pipeline (notebook 04)

For one uploaded photo:
1. Convert to RGB and run MTCNN with `keep_all=True`, so **every** face with confidence > 0.9 is used (not only the centre face, as in training).
2. Crop each face with the same square 30% margin and resize to 224x224, so faces look like the training crops.
3. Run both detectors on all faces of the photo as one batch; combined fake score = the higher of the two.
4. For every face, return its box, the crop, the verdict, confidence scores for both classes (fake and real, adding up to 1) and each detector's own score.
5. If no face is found, return an empty result, so the app can say so instead of guessing.

## Web app (Week 2)

![App on a group photo](screenshots/02_group_8_faces.png)

### Models used
| | My fine-tuned ViT (run 2) | CommunityForensics |
|---|---|---|
| Source | trained in this repo (notebook 03) | [buildborderless/CommunityForensics-DeepfakeDet-ViT](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) (pre-trained, used as is) |
| Architecture | ViT-Base/16, `timm` | ViT-Small, Hugging Face Transformers |
| Input | 224x224 face crop, mean/std 0.5 | its own image processor (384x384) |
| Output | 2 logits -> softmax, class 0 = Fake | 1 logit -> sigmoid = probability of fake |
| Trained on | edited and face-swapped images (Week 1 dataset) | ~2.7 M images from 4,803 generators |
| Catches | edited / swapped faces | fully AI-generated faces |

Combined: a face is **AI-Manipulated** if either probability of fake is at least 0.5. The app shows the combined score for both classes (Real % and AI-Manipulated %, adding up to 100%) and each detector's own probability of fake.

### Implementation
- `detector.py`: the pipeline, with no Streamlit code.
  - `load_models()` loads MTCNN, my ViT (weights from `models/`) and CommunityForensics (downloaded from Hugging Face on first use, about 90 MB, then cached).
  - `find_faces()` finds **every** face with MTCNN confidence > 0.9 and crops each one as a square with a 30% margin, resized to 224x224 (the same crop as in training).
  - `predict_image()` runs both detectors on all faces of the photo as one batch and returns, per face: crop, box, verdict, both confidence scores and each detector's score. It returns an empty list if no face is found.
- `app.py`: the Streamlit page.
  - Models are loaded once and cached (`st.cache_resource`), not on every upload.
  - Upload box accepts JPG, PNG and WEBP. Phone photos are rotated upright using their EXIF data, and images larger than 1600 px are shrunk first to keep MTCNN fast.
  - **Invalid file** (for example, a renamed text file): a red error message instead of a crash.
  - **No face found**: a yellow warning, and nothing is classified.
  - **Several faces**: every face is shown in a grid (up to 4 per row), each with its own verdict and scores.

### Setup (tested on macOS, Apple silicon, Python 3.14)
```bash
git clone https://github.com/Amlan239/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/25117024-AmlanAryan
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install facenet-pytorch --no-deps
```
The trained weights are too large for GitHub (327 MB) and are excluded by `.gitignore`. Download `vit_base_patch16_224.augreg2_in21k_ft_in1k_run2_best.pt` from the output of the Kaggle notebook [deepfake detection 2](https://www.kaggle.com/code/amlanaryan/deepfake-detection-2) and put it in a `models/` folder:
```bash
mkdir -p models
mv ~/Downloads/vit_base_patch16_224.augreg2_in21k_ft_in1k_run2_best.pt models/
```
(Some browsers save the file with a `.zip` ending, because a PyTorch `.pt` file is a zip archive inside. Rename it back to `.pt`, do not unzip it.)

### How to run
```bash
source .venv/bin/activate
python -m streamlit run app.py
```
The app opens at http://localhost:8501. Use `python -m streamlit` rather than plain `streamlit`: if another Python (for example conda's "base") is also installed, plain `streamlit` may start with that Python, which does not have PyTorch.

### Test examples and observations

| Screenshot | Image | Faces found | My ViT P(fake) | CommunityForensics P(fake) | App verdict |
|---|---|---|---|---|---|
| `01_group_4_faces.png` | my phone photo, 4 friends, sunglasses, cap | 4 | 0.000, 0.000, 0.000, 0.145 | 0.000 (all) | 4 x Real (85.5-100%) |
| `02_group_8_faces.png` | my phone photo, 8 friends, evening light | 8 | 0.000 (faces 1-4) | 0.000-0.005 (faces 1-4) | 8 x Real (98.9-100%) |
| `03_single_tilted_face.png` | my phone photo, 1 person, head tilted, glasses | 1 | 0.000 | 0.000 | Real (100%) |
| `04_no_face.png` | my landscape photo, no people | 0 | | | "No face was found" warning |
| `05_fake_stylegan2.png` | [thispersondoesnotexist.com](https://thispersondoesnotexist.com) (StyleGAN2, fully generated) | 1 | **0.000** | **1.000** | AI-Manipulated (100%) |
| `06_fake_week1_dataset.png` | Week 1 test set, `Test/Fake/fake_1005.jpg` (edited face) | 1 | **1.000** | **0.000** | AI-Manipulated (100%) |
| `07_invalid_file.png` | a text file renamed to `.jpg` | | | | "couldn't be read as an image" error |

Observations:
- **Each fake was caught by exactly one detector**, while the other one gave it a fake probability of 0.000. The StyleGAN2 face was caught only by CommunityForensics, the edited Week 1 face only by my ViT. This is the cross-dataset result from above, seen on single images, and the reason the app uses both.
- All 13 real faces in my own photos were called Real. The least confident one (85.5% Real) was a face with closed eyes and a cap, where my ViT gave 0.145 fake. MTCNN also found faces with sunglasses, at an angle, and fairly small faces in an 8-person group.
- These six photos are a demo, **not** a measure of accuracy. On the test sets, the combined detector flags 10-13% of real faces as fake (see above), so false alarms on real photos will happen even though none appeared here.
- The verdict is per face. In a photo with several faces, one face can be AI-Manipulated while the others are Real.

## Repository structure

```
notebooks/
  01_colab_vit_run1.ipynb      # Colab: data download, MTCNN crop experiments, ViT run 1, test, error analysis
  02_kaggle_face_crop.ipynb    # Kaggle: MTCNN face cropping of the full dataset (saved as notebook output)
  03_kaggle_vit_run2.ipynb     # Kaggle: ViT run 2 (robustness augmentation, 10 epochs) + test
  04_kaggle_pipeline.ipynb     # Kaggle (CPU): image pipeline, all faces -> both detectors -> verdict + scores
  05_kaggle_cross_dataset_tests.ipynb  # Kaggle: 140k Real and Fake Faces test, Hugging Face models, combined detector
results/
  confusion_matrix_run2.png
screenshots/                   # app screenshots used in the test examples
app.py                         # Streamlit web app
detector.py                    # image pipeline: MTCNN faces -> both detectors -> verdict + scores
models/                        # (not in git) trained weights, see Setup
requirements.txt
```

Model weights (`*.pt`, ~330 MB) and data are excluded by `.gitignore`. The trained run 2 weights are kept as the output of the Kaggle training notebook.

## How to reproduce (Kaggle, GPU T4)

1. Run `02_kaggle_face_crop.ipynb` with the Kaggle dataset attached (about 5 hours on one T4, since MTCNN processes images one by one). Its output (the `Faces/` crops) becomes `_output_.zip`.
2. In a new notebook, attach that notebook's output as input, enable GPU T4 and internet, and run `03_kaggle_vit_run2.ipynb` (it unzips the crops to `/tmp/crops`; about 3.8 hours for 10 epochs).

```bash
pip install -r requirements.txt
pip install facenet-pytorch --no-deps   # --no-deps: otherwise it downgrades PyTorch
```

With PyTorch >= 2.6, set `os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"` before creating `MTCNN`, because facenet-pytorch stores its weights in an older format.

Tested with torch 2.11, torchvision 0.26, timm 1.0.30, transformers 5.20.2 (Kaggle, Python 3.13) and torch 2.16.0, torchvision 0.29.2, timm 1.0.32, transformers 5.27.1, streamlit 1.69.0 (macOS, Python 3.14.6).

## Next steps
- Tune the combined cut-off on the validation sets to reduce false alarms.
- Compare with **EfficientNet-B0** and **ResNet-50** using the same crops, augmentation and schedule.
- Short-video support: sample frames, detect and classify faces per frame, aggregate scores.
- Deployment (Hugging Face Spaces or Streamlit Cloud), plus a demo video.
