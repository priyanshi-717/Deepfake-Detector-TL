# Deepfake Detector — Image & Video Analyzer (Week 1: Foundations & Face Extraction)

A modular computer vision pipeline that prepares images and short videos for deepfake classification by extracting frames, detecting faces with MediaPipe Tasks (BlazeFace), and saving padded facial crops.

## Week 1 Pipeline

```text
Input Image / Video
   └─> Frame Extraction (OpenCV: 1s interval or fixed frame step)
          └─> Face Detection (MediaPipe Tasks BlazeFace)
                 └─> Padded Face Cropping (20% margin) & Annotation
                        └─> Saved Frames, Face Crops & Visual Checks
```

## Project Structure

```text
Deepfake-Detector-TL/
├── assets/week1/          # Curated sample outputs for documentation
├── src/
│   ├── __init__.py
│   ├── image_processor.py # Image load, BGR/RGB swap, resize, crop, tensor conversion
│   ├── face_detector.py   # MediaPipe Tasks face detector + padded crops (0/1/multi-face)
│   └── video_processor.py # Video frame sampling + integrated face extraction pipeline
├── data/samples/          # Local test media (gitignored)
├── models/                # Auto-downloaded BlazeFace .tflite weights (gitignored)
├── outputs/               # Generated frames, crops, and visuals (gitignored)
├── requirements.txt
└── README.md
```

## Libraries Used

- **OpenCV (`opencv-python-headless`)** — Image/video decoding, BGR-to-RGB conversion, resizing (`INTER_AREA` for downscaling, `INTER_LINEAR` for upscaling), bounding-box annotation, and frame sampling. Using the headless build keeps deployment server-compatible.
- **NumPy** — Array representation and contiguous memory handling.
- **MediaPipe Tasks (`mediapipe.tasks.python.vision`)** — Stateless `IMAGE`-mode face detection using Google's `blaze_face_short_range.tflite` model.
- **PyTorch & TorchVision** — Tensor conversion (`(C, H, W)` `float32` normalized to `[0.0, 1.0]`).
- **Pillow** — Image utility support for upcoming classifier integration.

## Setup Instructions

```bash
git clone [https://github.com/arjitap/Deepfake-Detector-TL.git](https://github.com/arjitap/Deepfake-Detector-TL.git)
cd Deepfake-Detector-TL
git checkout feature/24123008-Arjita-week1

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Add non-private test media (`.jpg`/`.png` image or `.mp4`/`.mov`/`.webm` video) inside `data/samples/`. The BlazeFace model downloads automatically into `models/` on first run.

## How to Run

**1. Image Processing & Tensor Conversion**
```bash
python src/image_processor.py
# Or specify a file and square resize dimension:
python src/image_processor.py --image "data/samples/FACE .jpg" --size 224
```

**2. Face Detection & Cropping (Single Image)**
```bash
python src/face_detector.py
# Optional flags:
python src/face_detector.py --min-conf 0.3 --margin 0.2
```

**3. Video Frame Extraction & Face Cropping**
```bash
# Default: 1 frame every 1 second (capped at 30 sampled frames)
python src/video_processor.py

# Fixed frame interval:
python src/video_processor.py --frame-step 15

# Longer video (override the default safety cap of 30 sampled frames):
python src/video_processor.py --interval-sec 1 --max-frames 120
```

## Sample Outputs

Tested on a sample portrait (`161×148`, BGR → RGB swapped, resized to `224×224`, tensor `(3, 224, 224)` in `[0.0, 1.0]`; 1 face detected at `0.933` confidence, padded crop `86×86×3`) and a 1.5-minute video clip (`face-demographics-walking-and-pause`), verifying both fixed frame-step sampling and overriding `--max-frames` beyond the default 30-frame cap.

| Resized Image | Annotated Portrait | Cropped Face | Video Frame Annotated | Video Face Crop |
|---|---|---|---|---|
| ![Resized](assets/week1/week1_resized.jpg) | ![Portrait](assets/week1/FACE_annotated.jpg) | ![Face Crop](assets/week1/FACE_face_1.jpg) | ![Video Frame](assets/week1/video_annotated.jpg) | ![Video Crop](assets/week1/video_face_1.jpg) |

*(Missing faces are handled gracefully without crashing—`video_processor.py` saves the raw frame and skips cropping—and `--margin 0.2` keeps forehead, hairline, and jawline cues intact for Week 2 classification.)*

## Core Concepts (Week 1 Notes)

- **Images as Tensors:** Digital images load in OpenCV as `(H, W, C)` `uint8` NumPy arrays in `BGR` order (`0–255`). PyTorch models expect `(C, H, W)` `float32` tensors in `RGB` order scaled to `[0.0, 1.0]` (and normalized further by each model's processor in Week 2).
- **CNNs vs. Vision Transformers (ViTs):** CNNs apply local convolution filters across an image to build hierarchical features (edges → textures → facial parts). ViTs split the image into fixed-size patches, embed them like tokens, and apply self-attention across all patches to capture global spatial relationships (such as lighting or facial symmetry inconsistencies).
- **Why Pre-Trained Models:** Training deepfake classifiers from scratch requires large labeled datasets and GPU clusters. Starting from pre-trained Hugging Face weights leverages learned visual features directly for inference and saves compute.

## Roadmap

- **Week 1 (Done):** Image/video processing, MediaPipe Tasks face extraction, and reproducible setup.
- **Week 2 (Next):** Pre-trained Hugging Face classifier + Streamlit image MVP.
- **Week 3:** Video temporal score aggregation, model comparison, and benchmark evaluation.
- **Week 4:** UI polish, live deployment, short notes, and 2-minute demo video.