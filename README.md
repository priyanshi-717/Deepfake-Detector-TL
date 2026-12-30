# Deepfake Detector — Week 1: Foundations & Face Extraction

This repository implements the **Week 1 foundation** of the Deepfake Detection project: processing images and videos, converting images to PyTorch tensors, detecting faces with bounding boxes, and saving cropped face images for downstream classification.

> **Week 1 Milestone:**
> `Input Video → Frame Extraction → Face Detection → Face Cropping → Saved Face Images`
>
> *(No deep learning classifier is trained or integrated in Week 1—pre-trained model inference and the web app will follow in Week 2 / PR 2.)*

---

## Project Structure

```text
Deepfake-Detector-TL/
├── requirements.txt              # Week 1 Python dependencies
├── Contributing.md               # Fork, branch & Pull Request rules
├── notebooks/
│   ├── 01_image_basics.ipynb     # OpenCV loading, BGR→RGB, crop, resize, tensor conversion
│   ├── 02_video_frames.ipynb     # Extracted video frame inspection & grid display
│   └── 03_face_pipeline.ipynb    # Saved face/fallback crop verification & batch tensor creation
├── src/
│   ├── __init__.py
│   ├── extract_frames.py         # OpenCV video frame extraction (frame or second interval)
│   ├── detect_faces.py           # MediaPipe Tasks FaceDetector + Haar fallback + bbox drawing
│   ├── dataset.py                # Reusable PyTorch Dataset classes (prepared for future weeks)
│   └── train.py                  # Baseline transfer-learning training skeleton (dry-run ready)
├── screenshots/
│   ├── 00_week1_video_frames.png # Sample extracted frames from data/sample.mp4
│   └── 01_week1_face_extraction.png # Input → MediaPipe bounding box → cropped face
├── data/                         # Local sample image/video (git-ignored)
├── outputs/                      # Extracted frames, face crops, annotated frames (git-ignored)
└── models/                       # Cached MediaPipe .tflite model (git-ignored)
```

---

## Key Concepts Learned (Week 1)

1. **Digital Images as Pixels & Tensors**
   - OpenCV reads images as NumPy arrays of shape **`(H, W, C)`** with dtype `uint8` (`0–255`) in **BGR** channel order.
   - Matplotlib, MediaPipe, and PyTorch models expect **RGB** order, so we convert with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`.
   - Before feeding an image into PyTorch, we resize (e.g. `224×224`), scale pixel values to `[0.0, 1.0]`, normalize (ImageNet mean/std), rearrange axes from `(H, W, C)` → **`(C, H, W)`**, and add a batch dimension → **`(B, C, H, W)`**.
2. **Basic Image Operations**
   - **Resizing** standardizes varying input resolutions to fixed model input dimensions (`224×224`).
   - **Cropping** focuses on the region of interest (especially the face) and removes distracting background pixels.
   - **Color conversion** aligns BGR (OpenCV) with RGB (display & deep learning libraries).
3. **CNNs for Image Classification**
   - Convolutional Neural Networks slide learned filters across local patches of an image to build hierarchical features: edges → textures → facial parts → class prediction.
4. **Vision Transformers (ViTs) — Conceptual Level**
   - Instead of convolutions, ViTs split an image into fixed-size patches (e.g. `16×16` pixels), flatten and project them into tokens with positional embeddings, and apply **self-attention** to model relationships across the entire image globally.
5. **Pre-trained Models & Why We Use Them**
   - Training deep vision models from scratch demands huge labeled datasets and GPU compute. Pre-trained models already encode rich visual features from large datasets, allowing us to apply transfer learning or inference efficiently in later weeks.

---

## Libraries Used

- **OpenCV (`opencv-python`)** — Image/video loading, BGR↔RGB conversion, resizing, frame extraction, bounding-box drawing, and optional Haar Cascade fallback.
- **MediaPipe (`mediapipe`)** — Primary face detector using the MediaPipe Tasks `FaceDetector` (`blaze_face_short_range.tflite`).
- **PyTorch & Torchvision (`torch`, `torchvision`)** — Tensor conversion, normalization, batching, and reusable `Dataset` utilities.
- **NumPy (`numpy`)** — Array representation and manipulation.
- **Matplotlib (`matplotlib`)** — Displaying RGB images, video frame grids, and crop previews.
- **Jupyter (`jupyter`, `ipykernel`)** — Interactive exploration notebooks.

---

## Setup Instructions

1. **Fork and clone your repository:**
   ```bash
   git clone <your-fork-url>
   cd Deepfake-Detector-TL
   ```
2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. **Add sample media locally (not committed to Git):**
   - Place a test portrait image at `data/sample.jpg`
   - Place a test video at `data/sample.mp4`

> **First run note:** When running `src/detect_faces.py` with the default `mediapipe` backend, the lightweight `blaze_face_short_range.tflite` model (~230 KB) is downloaded automatically to `models/` (git-ignored). If offline, pass `--backend haar` to use OpenCV's built-in Haar Cascade.

*(You can also run the notebooks in Google Colab by uploading `data/sample.jpg` and `data/sample.mp4` and installing the packages in `requirements.txt`.)*

---

## How to Run

### 1. Explore Image Basics (Notebook)
Open and run [`notebooks/01_image_basics.ipynb`](notebooks/01_image_basics.ipynb) to inspect pixel shape/dtype, BGR→RGB conversion, center cropping, resizing to `224×224`, and conversion to a normalized `(1, 3, 224, 224)` PyTorch tensor.

### 2. Extract Video Frames (`src/extract_frames.py`)
```bash
# Fixed frame interval (1 frame every 10 frames)
python -m src.extract_frames --video data/sample.mp4 --output-dir outputs/frames --every-n-frames 10

# Or roughly 1 frame every 1 second (computed from video FPS)
python -m src.extract_frames --video data/sample.mp4 --output-dir outputs/frames --every-n-seconds 1.0
```
Inspect the extracted frames with [`notebooks/02_video_frames.ipynb`](notebooks/02_video_frames.ipynb).

### 3. Detect, Annotate & Crop Faces (`src/detect_faces.py`)
```bash
# Primary backend: MediaPipe Tasks FaceDetector (saves crops + bounding-box annotated frames)
python -m src.detect_faces --frames-dir outputs/frames --faces-dir outputs/faces --annotated-dir outputs/annotated --backend mediapipe

# Optional: Haar Cascade fallback
python -m src.detect_faces --backend haar

# Optional: save full frame whenever no face is detected
python -m src.detect_faces --backend mediapipe --fallback-full-frame
```
Verify saved crops and batch tensor loading in [`notebooks/03_face_pipeline.ipynb`](notebooks/03_face_pipeline.ipynb).

---

## Sample Outputs & Observations

### Extracted Video Frames (`data/sample.mp4`)
![Extracted Video Frames](screenshots/00_week1_video_frames.png)

### Face Detection, Bounding Box & Cropping (`data/sample.jpg`)
![Face Extraction Pipeline](screenshots/01_week1_face_extraction.png)

### Observations (MediaPipe vs. Haar Cascade)
- On **`data/sample.jpg`** (clear frontal portrait), MediaPipe detected the face cleanly with `confidence = 0.93` and saved a padded `213×213` RGB crop.
- On **`data/sample.mp4`** (97 extracted frames from a non-face snake enclosure video):
  - **OpenCV Haar Cascade** produced **5 false-positive detections** (`frame_0033`, `frame_0034`, `frame_0084`, `frame_0085`, `frame_0086`) on reflections/leaves.
  - **MediaPipe BlazeFace** produced only **1 false-positive detection** (`frame_0058`), making it significantly more reliable as the primary detector.
- When no face is detected, `src/detect_faces.py` cleanly skips the frame (or saves a full-frame fallback when `--fallback-full-frame` is explicitly enabled).

---

## Git & Pull Request Guidelines

- Branch naming convention: `feature/ENROLLMENTNUMBER-STUDENTNAME`
- Push only to **your fork** (never directly to the original repository)
- Open a PR targeting the original repository's `main` branch (do **not** merge your own PR)
- Never commit API keys, credentials, `.venv/`, model weights, or private datasets
