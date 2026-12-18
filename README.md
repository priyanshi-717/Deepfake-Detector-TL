# Deepfake Detection System

A computer vision-based project focused on detecting and extracting human faces from images and videos as the foundation for building a deepfake detection system.

**Current Stage: Week 1 — Computer Vision Foundations**

## 1. Project Overview

The project aims to develop a system that can identify whether an uploaded image or video contains real or manipulated facial content.

The initial stage focuses on building the computer vision pipeline required for subsequent deepfake classification.

## 2. Features Implemented

### Image Processing
- Upload images directly through Google Colab.
- Face detection using MediaPipe's pretrained BlazeFace models.
- Implementation of both Short-Range and Full-Range face detectors.
- Visualization of detected faces using bounding boxes.
- Automatic extraction and cropping of detected faces.

### Video Processing
- Upload videos directly through Google Colab.
- Extract video properties such as:
  - Frames per second (FPS)
  - Total number of frames
  - Video resolution
  - Video duration
- Extract frames at approximately one-second intervals.
- Detect faces in extracted video frames using MediaPipe.
- Crop and collect detected faces from video frames.
- Visualize extracted frames and cropped faces.

## 3. Technologies and Libraries

| Library / Tool | Purpose |
|---|---|
| Python | Core programming language |
| OpenCV | Image and video processing |
| MediaPipe | Face detection using BlazeFace |
| NumPy | Image array operations |
| Matplotlib | Visualization |
| Google Colab | Development and execution environment |

## 4. Face Detection Models

Two pretrained MediaPipe BlazeFace models are implemented:

**Short-Range Detector**
- Designed primarily for detecting nearby faces.
- Useful for close-up facial images and videos.

**Full-Range Detector**
- Designed to detect faces at greater distances.
- Useful for images and videos containing faces farther from the camera.

Both detectors are evaluated on uploaded images.

## 5. Project Structure

The current implementation is organized into the following sections:

1. Environment Setup
2. MediaPipe Face Detector Initialization
3. Image-Based Face Detection
4. Face Cropping
5. Video Upload and Processing
6. Video Frame Extraction
7. Face Detection in Video Frames
8. Visualization of Extracted Frames and Faces

## 6. How to Run

The project currently runs in Google Colab.

1. Clone or download this repository.
2. Open `Deepfake_Detector_Week1.ipynb` in Google Colab.
3. Execute the notebook cells sequentially.
4. Upload an image when prompted to test image-based face detection.
5. Upload a video when prompted to test video processing and frame extraction.
6. Inspect the detected faces, cropped regions, and extracted frames.

The required MediaPipe model files are downloaded automatically by the notebook.

## 7. Current Limitations

- Face detection and cropping are implemented, but deepfake classification is not yet integrated.
- Image resizing and normalization for classifier input are not yet implemented.
- Video processing currently samples approximately one frame per second.
- The system does not yet generate Real/Fake predictions.

## 8. Upcoming Work

- Integrate a pretrained deepfake image classifier using Hugging Face.
- Implement model-specific image preprocessing.
- Develop image-based Real/Fake prediction.
- Extend the pipeline to video-level deepfake detection.
- Aggregate predictions across sampled video frames.
- Build a web interface for user uploads and prediction results.

---

**Note:** This repository is under active development. The current version establishes the computer vision and face-extraction foundation for the complete deepfake detection system.
