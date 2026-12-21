# Deepfake Detector: Week 1 (Foundations & Face Extraction)

Pipeline built this week:

```
Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images
```

## Project structure

```
Deepfake-Detector-TL/
├── src/
│   ├── image_basics.py   # load, BGR<->RGB, resize, crop, image -> tensor
│   ├── video_frames.py   # frame extraction (every N seconds / every N frames)
│   ├── face_detect.py    # MediaPipe face detection, boxes, cropping
│   └── pipeline.py       # end-to-end pipeline
├── data/videos/          # put your sample videos here (not committed)
├── outputs/              # frames, annotated frames, cropped faces
├── samples/              # a few sample outputs/screenshots for the PR
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone https://github.com/<your-username>/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
git checkout feature/ENROLLMENTNUMBER-STUDENTNAME
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Google Colab: `!pip install -r requirements.txt` (use `opencv-python-headless` if display errors occur).

## How to run

```bash
# 1. Image basics (prints shapes, channel order, tensor info)
python src/image_basics.py --image samples/face.jpg --show

# 2. Frame extraction: one frame per second, or every 10th frame
python src/video_frames.py --video data/videos/sample.mp4 --every-seconds 1
python src/video_frames.py --video data/videos/sample.mp4 --every-n 10

# 3. Full pipeline
python src/pipeline.py --video data/videos/sample.mp4 --every-seconds 1
```

Outputs: `outputs/frames/`, `outputs/annotated/` (bounding boxes), `outputs/faces/` (224x224 crops).

## Implementation notes

**Images as tensors.** OpenCV loads an image as a NumPy array of shape (H, W, 3), uint8, in **BGR** order. PyTorch models expect (C, H, W), float32, usually in [0, 1] and RGB. `to_tensor` converts BGR->RGB, scales by 1/255, and permutes the axes.

**Frame sampling.** `step = round(fps * seconds)` for time-based sampling, or a fixed frame interval. Sampling avoids near-duplicate consecutive frames.

**Face detection.** MediaPipe Face Detection (`model_selection=1`, for faces farther from the camera). If the legacy MediaPipe API is unavailable, it falls back to OpenCV's Haar cascade. Boxes are expanded by a 20% margin (clamped to image bounds) before cropping. Frames with no face are skipped and reported in the summary.

**CNNs vs ViTs (concept summary).**
- A CNN slides learned filters over the image, building from edges to textures to parts to objects. Convolutions give locality and translation-equivariance.
- A Vision Transformer splits the image into patches (e.g. 16x16), embeds them as tokens, and uses self-attention so every patch can relate to every other patch, capturing global context.
- Pre-trained models (trained on large datasets like ImageNet) are reused and fine-tuned, since training from scratch needs far more data and compute.

## Sample outputs

Add screenshots to `samples/` (annotated frame with boxes, a grid of cropped faces) and link them here.

## Notes

No API keys, credentials or private datasets are included. Use only videos you have the right to use.
