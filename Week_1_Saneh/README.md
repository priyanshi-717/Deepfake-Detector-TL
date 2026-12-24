# Deepfake Detection - Week 1

## Foundations and Face Extraction

## Project Overview

This project establishes the computer vision foundation
for a Deepfake Detection system using Python.

The implementation focuses on image processing,
video processing, frame extraction, face detection,
and face cropping.

No deepfake classification model is trained in Week 1.

## Objectives

- Understand digital images and pixels.
- Perform basic image processing operations.
- Convert images into PyTorch tensors.
- Understand CNNs and Vision Transformers.
- Understand pre-trained models.
- Extract frames from videos.
- Detect and crop human faces.
- Build an automated face extraction pipeline.

## Technologies and Libraries

| Library | Purpose |
|---|---|
| Python | Programming language |
| Google Colab | Development environment |
| OpenCV | Image and video processing |
| NumPy | Numerical operations |
| PyTorch | Tensor conversion |
| MediaPipe | Face detection |
| Matplotlib | Output visualization |

## Implemented Features

- Image loading and visualization
- BGR to RGB conversion
- Grayscale conversion
- Image resizing and cropping
- Pixel normalization
- Image-to-tensor conversion
- Video metadata analysis
- Video frame extraction
- MediaPipe BlazeFace detection
- Bounding box visualization
- Multiple face detection
- Face cropping with 20 percent padding
- Face resizing to 224 x 224 pixels
- Handling frames without detected faces
- Automated video-to-face extraction
- Pipeline output validation

## Project Workflow

Input Video -> Frame Extraction -> Face Detection
-> Bounding Box Generation -> Face Cropping
-> Saved Face Images -> Output Validation

## Project Structure

- Deepfake_Detection_Week_1.ipynb
- README.md
- requirements.txt
- sample_outputs/
  - extracted_frames/
  - detected_faces/
  - cropped_faces/
  - processing_summary.txt

## Installation

Install the required dependencies using:

    pip install -r requirements.txt

## How to Run

1. Open Deepfake_Detection_Week_1.ipynb in Google Colab.
2. Run the environment setup cell.
3. Execute the notebook cells sequentially.
4. Upload a sample image for image processing.
5. Upload a video for frame extraction.
6. Run face detection and cropping.
7. Test the automated pipeline using another video.
8. Verify the generated outputs.

The MediaPipe BlazeFace model is downloaded
automatically during face detection setup.

## Experimental Results

| Parameter | Result |
|---|---:|
| Total Video Frames | 1138 |
| Extracted Frames | 38 |
| Frames With Detected Faces | 37 |
| Frames Without Detected Faces | 1 |
| Cropped Faces Saved | 37 |
| Face Image Size | 224 x 224 |
| Processing Time | 3.19 seconds |
| Face Detection Coverage | 97.37% |

Face detection coverage does not represent
deepfake classification accuracy.

Processing time may vary depending on hardware,
video resolution, and video duration.

## Sample Outputs

The sample_outputs directory contains:

- Extracted video frames
- Annotated face detection images
- Cropped facial images
- Processing summary

## Concepts Covered

- Digital images and pixels
- Image channels and colour spaces
- Image normalization
- PyTorch tensors
- Convolutional Neural Networks (CNNs)
- Vision Transformers (ViTs)
- Pre-trained models
- Video frame extraction
- Face detection and cropping

## Limitations

- Poor lighting may affect face detection.
- Small or partially visible faces may be missed.
- Extreme face angles may reduce detection performance.
- Resizing may distort the original aspect ratio.
- This implementation does not classify real or fake faces.

## Future Work

- Deepfake dataset preparation
- Pre-trained model integration
- Real and fake image classification
- Model training and fine-tuning
- Performance evaluation
- Video-based deepfake detection

## Learning Resources

- OpenCV: https://docs.opencv.org/
- PyTorch: https://pytorch.org/tutorials/
- MediaPipe: https://ai.google.dev/edge/mediapipe/solutions/guide
- 3Blue1Brown Neural Networks Series

## Conclusion

The Week 1 implementation establishes a computer
vision foundation for deepfake detection.

The automated pipeline extracts video frames,
detects faces, crops facial regions, and saves
processed images for future model development.

## Author

Saneh

## Project Status

Week 1 - Core Implementation Completed.
