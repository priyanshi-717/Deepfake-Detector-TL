# Deepfake Detection Web App — Week 1 Submission
**Contributor:** Meghanachowdhary

## Overview
Week 1 establishes the computer vision preprocessing pipeline for the Deepfake Detection project: loading images, converting color channels, transforming images into PyTorch tensors, extracting video frames at fixed intervals, and detecting/cropping faces.

## Project Structure
```text
├── week1/
│   ├── 01_image_basics.py       # BGR/RGB conversion, resizing, cropping, PyTorch tensor conversion
│   ├── 02_video_frames.py       # Video loading and fixed-interval frame extraction
│   ├── 03_face_extraction.py    # Face detection, bounding boxes, and face cropping
│   └── sample_outputs/          # Sample extracted frames, bounding-box previews, and cropped faces
├── requirements.txt             # Project dependencies
└── README.md                    # Documentation and setup instructions
```

## Libraries Used
- **OpenCV (`opencv-python`):** Image loading, color conversion (BGR ↔ RGB), resizing, cropping, video frame extraction, and Haar Cascade face detection with bounding-box annotations.
- **PyTorch (`torch`):** Converting image arrays into normalized `(C, H, W)` float tensors.
- **NumPy (`numpy`):** Matrix and pixel array manipulation.

## Setup & How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place a test image (`sample.jpg`) and a test video (`sample.mp4`) in the root directory.
3. Run each script in sequence:
   ```bash
   python week1/01_image_basics.py
   python week1/02_video_frames.py
   python week1/03_face_extraction.py
   ```
