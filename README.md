# Deepfake Detector

Week 1: Foundations and Face Extraction

## Overview

This project builds a Deepfake Detection web app. Week 1 covers the foundation: a computer vision pipeline that takes a video or image, extracts frames, detects faces and saves cropped faces for later classification.

    Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images

## Libraries Used

| Library | Purpose |
|---|---|
| OpenCV | Reading images and videos, resizing, cropping, colour conversion, drawing boxes |
| NumPy | Array operations on images |
| PyTorch | Converting images to tensors |
| MediaPipe | Face detection (BlazeFace short-range model) |

## Project Structure

    Deepfake-Detector-TL/
    ├── src/
    │   ├── record_sample.py     # records a sample video/photo from the webcam
    │   ├── image_basics.py      # Task 3: image loading, conversion, resize, crop, tensor
    │   ├── video_frames.py      # Task 4: frame extraction from video
    │   └── extract_faces.py     # Task 5: full face detection + cropping pipeline
    ├── models/
    │   └── blaze_face_short_range.tflite
    ├── outputs/
    │   ├── image_basics/        # outputs of image_basics.py
    │   ├── faces/               # cropped face images
    │   └── screenshots/         # frames with bounding boxes drawn
    ├── requirements.txt
    └── README.md

## Setup

    git clone https://github.com/Shadcosmo/Deepfake-Detector-TL.git
    cd Deepfake-Detector-TL
    git checkout feature/26119033-Priyanshu-Raj
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    mkdir -p data outputs/frames outputs/faces outputs/screenshots outputs/image_basics

Download the face detection model if it is missing:

    curl -L -o models/blaze_face_short_range.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

Put your own `sample.mp4` and `sample.jpg` in `data/`, or record them with `python src/record_sample.py`. The `data/` folder is git-ignored.

## How to Run

    # Task 3: image basics
    python src/image_basics.py data/sample.jpg

    # Task 4: extract one frame per second from a video
    python src/video_frames.py data/sample.mp4 1

    # Task 5: full pipeline (video or image)
    python src/extract_faces.py data/sample.mp4 1
    python src/extract_faces.py data/sample.jpg

## Implementation Details

### Image processing (`image_basics.py`)
- Loads an image with OpenCV and prints its height, width, channels and dtype.
- Converts BGR to RGB, resizes to 224x224 and center-crops using NumPy slicing.
- Converts the image to a PyTorch tensor: shape (H, W, C) uint8 becomes (C, H, W) float in [0, 1], then normalises with ImageNet mean/std and adds a batch dimension (1, C, H, W).

### Video processing (`video_frames.py`)
- Opens a video with `cv2.VideoCapture`, reads FPS and frame count.
- Saves one frame every N seconds (fixed frame interval = FPS x N) to `outputs/frames/`.

### Face detection and cropping (`extract_faces.py`)
- Samples frames from a video (or takes a single image).
- Detects faces with the MediaPipe BlazeFace model.
- Draws bounding boxes (with confidence scores) and saves them to `outputs/screenshots/`.
- Crops each face with 20% padding (clamped to the image borders) and saves it to `outputs/faces/`.
- If no face is detected, the frame is skipped with a message and counted in the final summary.
- If multiple faces appear, each one is saved as a separate crop.

## Results

Sample data: a public-domain NASA astronaut portrait (bundled with scikit-image) and a 10-second video made from it with a slow zoom (1 frame/second sampled). Faces were detected and cropped in the video frames and in the single photo, and a blank image with no face was handled gracefully with a skip message. Personal webcam recordings are kept out of the repository for privacy.

## Run on Google Colab

Open `notebooks/Week1_Colab.ipynb` in Google Colab (File > Upload notebook). Run the cells in order: the notebook clones this repo, installs the libraries, lets you upload any video, then extracts frames, detects and crops faces, shows the results and offers a zip download. A free GPU can be enabled from Runtime > Change runtime type.

## Concepts Learned

**Images as pixels and tensors.** A digital image is a grid of pixels. A colour image is stored as a 3D array of shape H x W x 3 (height, width, channels), each value 0-255. PyTorch models expect a tensor of shape C x H x W with float values, usually scaled to [0, 1] and normalised, plus a batch dimension, so the model sees N x C x H x W.

**BGR vs RGB.** OpenCV loads and saves images in BGR order for historical reasons, while most libraries (MediaPipe, PyTorch models, matplotlib) expect RGB. Skipping the conversion swaps the red and blue channels and gives wrong colours, and can hurt model accuracy.

**CNNs.** A Convolutional Neural Network slides small learnable filters over the image. Early layers detect edges and textures, deeper layers detect parts like eyes or mouths. Pooling layers shrink the feature maps, and final fully connected layers turn the features into class probabilities (for example Real vs Fake).

**Vision Transformers (ViTs).** A ViT splits the image into fixed-size patches (such as 16x16), turns each patch into a vector (like a word token), and passes them through transformer self-attention layers. Attention lets every patch look at every other patch, so the model captures global relationships across the image. CNNs are strong with local patterns, and ViTs tend to do well with global context given enough data.

**Pre-trained models.** Models trained on huge datasets have already learned general visual features. Training from scratch needs a lot of data, compute and time. Reusing a pre-trained model (and optionally fine-tuning it) gives better results with far less effort, which is why Week 2 uses a pre-trained HuggingFace deepfake classifier.

## Sample Outputs

See `outputs/screenshots/` for frames with detected faces boxed, `outputs/faces/` for cropped faces, and `outputs/image_basics/` for the image processing results.

## Roadmap

- [x] Week 1: Foundations, frame extraction, face detection and cropping
- [ ] Week 2: Pre-trained deepfake classifier and Streamlit app
- [ ] Week 3: Video analysis and model comparison
- [ ] Week 4: Polish, deploy and demo
