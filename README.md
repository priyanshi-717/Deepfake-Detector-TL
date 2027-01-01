# Deepfake Detector (Weeks 1 & 2)

A modular computer vision and transfer-learning project that extracts faces from images/videos and detects potentially AI-manipulated faces using a pre-trained Vision Transformer (`prithivMLmods/Deep-Fake-Detector-v2-Model`) served through an interactive **Streamlit** web application.

> **Evaluation & Ethics Disclaimer:** This repository is an educational MVP built for Weeks 1 and 2 of the Deepfake Detection project. Predictions represent softmax probabilities from a pre-trained model on its fine-tuning distribution—they are **not** forensic proof, and no claim of high real-world accuracy is made from a handful of sample tests.

---

## Project Structure

```text
Deepfake-Detector-TL/
├── app.py                        # Week 2: Interactive Streamlit web app
├── requirements.txt              # Project dependencies
├── Contributing.md               # Fork/branch/PR guidelines
├── notebooks/
│   ├── 01_image_basics.ipynb     # Image loading, BGR→RGB, resize, crop, tensor conversion
│   ├── 02_video_frames.ipynb     # Video frame extraction & inspection
│   └── 03_face_pipeline.ipynb    # Face crop verification & tensor pipeline
├── src/
│   ├── __init__.py
│   ├── extract_frames.py         # OpenCV frame extraction (per-frame or per-second interval)
│   ├── detect_faces.py           # MediaPipe Tasks FaceDetector + Haar fallback + bbox drawing
│   ├── detector.py               # Hugging Face ViT deepfake classifier wrapper
│   ├── pipeline.py               # End-to-end image detection pipeline (single/multi/no-face)
│   ├── dataset.py                # PyTorch Dataset classes for future fine-tuning
│   └── train.py                  # Baseline transfer-learning training script (dry-run ready)
├── screenshots/                  # Verified demo outputs for Weeks 1 & 2
├── data/                         # Local sample inputs (git-ignored)
├── outputs/                      # Extracted frames, crops, annotated outputs (git-ignored)
└── models/                       # Cached MediaPipe .tflite model (git-ignored)
```

---

## Fundamentals Covered (Weeks 1 & 2)

- **Images as Pixels & Tensors:** OpenCV loads images as `(H, W, C)` NumPy arrays in **BGR** channel order (`uint8`, `0–255`). Before passing them to Matplotlib, MediaPipe, PIL, or PyTorch/ViT models, they are converted to **RGB**, resized (e.g., `224×224`), scaled/normalized, and rearranged to `(C, H, W)` float tensors (with a batch dimension `(B, C, H, W)` during inference).
- **CNNs vs. Vision Transformers (ViTs):**
  - *CNNs* (e.g., ResNet, EfficientNet) slide learned convolutional filters over local pixel neighborhoods, progressively capturing edges → textures → higher-level facial features.
  - *ViTs* split an image into fixed-size patches (here `16×16` pixels), embed each patch as a token, add positional embeddings, and apply **self-attention** across all patches globally to spot subtle inconsistencies across the whole face.
- **Pre-trained Models & Transfer Learning:** Training a deep classifier from scratch requires massive labeled datasets and GPU compute. Pre-trained models already know rich visual representations (edges, lighting, skin texture, geometry). Transfer learning adapts those weights to deepfake detection, saving time and improving generalization on limited data.
- **Logits, Softmax & Confidence Scores:** A classifier outputs unnormalized scores called **logits** (one per class). Applying `softmax` turns logits into probabilities that sum to `1.0` (`100%`). Here we always inspect `model.config.id2label` dynamically rather than hardcoding class indices.

---

## Pipelines

### Week 1 — Video → Face Extraction
```text
Input Video → Frame Extraction (OpenCV) → Face Detection (MediaPipe / Haar) → Bounding Box & Crop → Saved Face Images
```

### Week 2 — Image Deepfake Detection MVP
```text
Input Image → Face Detection → Face Cropping (with padding) → ViT Preprocessing (224×224 RGB) → Deepfake Classification → Real / AI-Manipulated Confidence Scores
```

---

## Model Selected (Week 2)

| Property | Value |
| --- | --- |
| **Hugging Face Model ID** | [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) |
| **Architecture** | `ViTForImageClassification` (`vit`, fine-tuned from `google/vit-base-patch16-224-in21k`) |
| **Parameters** | `85,800,194` (~85.8M) |
| **Input Preprocessing** | `ViTImageProcessor`: RGB `224 × 224`, `patch_size=16`, mean `(0.5, 0.5, 0.5)`, std `(0.5, 0.5, 0.5)` |
| **Raw Labels (`id2label`)** | `{0: 'Realism', 1: 'Deepfake'}` (displayed as `Real` / `AI-Manipulated`) |
| **Framework** | Hugging Face `transformers` + PyTorch |

> **Why this model & mentor-review note:** It uses a well-documented ViT-base architecture fine-tuned specifically on an expanded real-vs-deepfake image dataset (`prithivMLmods/Deepfake-vs-Real-v2`) and loads cleanly with `AutoImageProcessor` and `AutoModelForImageClassification`. Note that older/static datasets can experience concept drift against newer generative models, and blur/heavy compression can trigger false positives (see observations below). Please confirm model approval with the project mentors before final evaluation.

### Face Detector Backend
- **Primary:** MediaPipe Tasks `FaceDetector` (`blaze_face_short_range.tflite`, auto-downloaded to `models/` on first run, git-ignored).
- **Fallback:** OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`), selectable via `--backend haar` or the Streamlit sidebar.

---

## Setup & Installation

### 1. Clone and create a virtual environment
```bash
git clone <your-fork-url>
cd Deepfake-Detector-TL
python -m venv .venv
```

Activate it:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

### 2. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **First run note:** The MediaPipe BlazeFace model (~230 KB) and the Hugging Face ViT weights (~340 MB) are downloaded automatically and cached locally (`models/` and `~/.cache/huggingface/`). No API key or HF token is required for public inference.

### 3. Google Colab Usage
Week 1 notebooks (`notebooks/01_image_basics.ipynb`, `02_video_frames.ipynb`, `03_face_pipeline.ipynb`) can be opened in Colab after uploading a sample image/video to `data/` and installing the packages in `requirements.txt`.

---

## How to Run

### Week 1 — Extract Frames from a Video
```bash
# Extract 1 frame every 10 frames
python -m src.extract_frames --video data/sample.mp4 --output-dir outputs/frames --every-n-frames 10

# Or extract roughly 1 frame every 1 second
python -m src.extract_frames --video data/sample.mp4 --output-dir outputs/frames --every-n-seconds 1.0
```

### Week 1 — Detect, Annotate & Crop Faces
```bash
# Default: MediaPipe Tasks FaceDetector
python -m src.detect_faces --frames-dir outputs/frames --faces-dir outputs/faces --annotated-dir outputs/annotated --backend mediapipe

# Optional OpenCV Haar fallback or full-frame fallback when no face is found
python -m src.detect_faces --backend haar --fallback-full-frame
```

### Week 2 — Single-Model Inference CLI
```bash
python -m src.detector --image data/sample.jpg
```

### Week 2 — Full Image Detection Pipeline CLI
```bash
python -m src.pipeline --image data/sample.jpg --backend mediapipe --save-annotated screenshots/02_image_pipeline_sample.jpg
```
Add `--fallback-full-frame` to classify images even when no face is detected.

### Week 2 — Interactive Streamlit Web App
```bash
streamlit run app.py
```
Then open the local URL shown in the terminal (usually `http://localhost:8501`). Features include:
- Image upload (`JPG`, `JPEG`, `PNG`, `WEBP`) with graceful invalid/corrupted file handling
- Optional preview toggle using `data/sample.jpg`
- Side-by-side original image and annotated bounding-box result
- Multi-face support: per-face crops, independent `Real` / `AI-Manipulated` predictions, and confidence bars for **both** classes
- No-face handling with optional full-frame fallback toggle
- Expandable technical panel showing raw model labels, probabilities, logits, bounding boxes, and device
- Sidebar controls for face detector backend, confidence threshold, and crop padding ratio

---

## Test Results & Observations

All tests below were run locally on CPU using `prithivMLmods/Deep-Fake-Detector-v2-Model` and `MediaPipe BlazeFace` (unless noted).

| Test Case | Detector | Crop / Mode | Prediction | Real Score | AI-Manipulated Score |
| --- | --- | --- | --- | --- | --- |
| `data/sample.jpg` (real portrait) | MediaPipe (`conf=0.93`) | Padded face crop (`213×213`) | **Real** | **77.90%** | 22.10% |
| `data/sample.jpg` (real portrait) | Haar Cascade | Padded face crop (`225×225`) | **Real** | **62.59%** | 37.41% |
| `data/sample.jpg` (real portrait) | None | Un-cropped full image | AI-Manipulated *(false positive)* | 27.46% | **72.54%** |
| Multi-face smoke test (left = original) | MediaPipe (`conf=0.91`) | Face #1 crop | **Real** | **71.20%** | 28.80% |
| Multi-face smoke test (right = flipped + `9×9` Gaussian blur) | MediaPipe (`conf=0.92`) | Face #2 crop | AI-Manipulated | 38.07% | **61.93%** |
| `outputs/frames/frame_0033.jpg` (non-face snake video frame) | MediaPipe | `fallback=False` | Skipped cleanly | — | — |
| `outputs/frames/frame_0033.jpg` (non-face snake video frame) | MediaPipe | `fallback=True` (full frame) | AI-Manipulated *(OOD scene)* | 44.80% | **55.20%** |
| `outputs/faces/frame_0033_face_00.jpg` (Haar false-positive crop) | Haar Cascade | False-positive crop | AI-Manipulated | 29.37% | **70.63%** |

*Raw logits for `data/sample.jpg` (MediaPipe face crop):* `{'Realism': 0.7046, 'Deepfake': -0.5550}`.

### Key Takeaways
1. **Face cropping makes a major difference:** On `data/sample.jpg`, passing the full un-cropped portrait (heavy bokeh + jersey logos) flipped the prediction to *AI-Manipulated (72.54%)*, whereas cropping to the face correctly predicted *Real (77.90%)*.
2. **MediaPipe vs. Haar Cascade on non-face video:** Across 97 frames extracted from `data/sample.mp4` (a non-face snake enclosure video), Haar Cascade produced **5 false-positive faces**, while MediaPipe BlazeFace produced only **1**.
3. **Sensitivity to blur/post-processing:** Applying a `9×9` Gaussian blur and horizontal flip to a real face shifted the prediction from *Real (71.20%)* to *AI-Manipulated (61.93%)*—showing that pre-trained detectors can confuse smoothing or compression artifacts with synthetic generation.
4. **Out-of-distribution scenes:** Full-frame fallback on a non-face scene yielded a near-coin-flip score (`55.20%` fake), reinforcing that this model is primarily suited for **cropped human faces** rather than arbitrary scenes.

---

## Sample Screenshots

### Week 1 — Video Frame Extraction (`data/sample.mp4`)
![Week 1 Video Frames](screenshots/00_week1_video_frames.png)

### Week 1 — Face Detection, Bounding Box & Cropping
![Week 1 Face Extraction](screenshots/01_week1_face_extraction.png)

### Week 2 — Single-Face Image Pipeline (`data/sample.jpg`)
![Single-Face Pipeline](screenshots/02_image_pipeline_sample.jpg)

### Week 2 — Multi-Face Detection & Per-Face Confidence Scores
![Multi-Face Pipeline Demo](screenshots/03_multiface_pipeline_demo.png)

### Week 2 — No-Face Handling (`fallback=False` vs. `fallback=True`)
![No-Face Handling](screenshots/04_no_face_handling.png)

---

## Git Workflow & Pull Request Checklist

Follow the project submission instructions:
1. Fork the original repository and clone your fork.
2. Create/rename your branch using your enrollment number and name:
   ```bash
   git branch -m feature/ENROLLMENTNUMBER-STUDENTNAME
   ```
3. Push your branch to **your fork** (do **not** push directly to the original repo and do **not** merge your own PR):
   ```bash
   git push -u origin feature/ENROLLMENTNUMBER-STUDENTNAME
   ```
4. Open a Pull Request from your fork branch to the original repository's `main` branch.
5. Share both your **fork repository URL** and **PR URL** for evaluation.
6. Double-check that no API keys, `.venv/`, model weights, or private datasets are committed.
