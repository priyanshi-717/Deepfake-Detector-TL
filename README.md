 # Deepfake Detector

An AI-powered deepfake detection web application designed to identify potentially manipulated images and videos using Computer Vision and Deep Learning.

## Project Overview

The increasing accessibility of generative AI has made it easier to create realistic synthetic images and manipulated videos. Identifying such content has become an important challenge.

This project aims to develop an interactive application that analyzes uploaded images and short videos, detects human faces, and uses pretrained deep learning models to classify the extracted faces as **Real** or **Fake**.

The project follows a beginner-friendly approach, focusing on understanding and implementing an end-to-end deepfake detection pipeline without training large models from scratch.

## Objectives

- Detect and extract faces from images and video frames.
- Explore pretrained deepfake detection models.
- Classify facial images as Real or Fake.
- Analyze videos by sampling frames and aggregating predictions.
- Display prediction results and confidence scores through a web interface.
- Evaluate model performance using appropriate classification metrics.

## Planned Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Hugging Face | Pretrained model integration |
| OpenCV | Image and video processing |
| MediaPipe / MTCNN | Face detection |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and collaboration |

## Planned Workflow

1. **Media Input:** Accept an image or short video from the user.
2. **Face Detection:** Identify faces in images and sampled video frames.
3. **Preprocessing:** Crop and prepare detected faces for model inference.
4. **Classification:** Pass the processed faces through a pretrained deepfake detection model.
5. **Prediction:** Generate Real/Fake predictions and confidence scores.
6. **Video Analysis:** Aggregate predictions across sampled frames.
7. **Visualization:** Display the analysis results through an interactive web application.


## Current Project Status

**Initial development and environment setup.**

The implementation, model integration, evaluation and deployment are planned development milestones.

## Expected Deliverables

- Image and video face-extraction pipeline.
- Real/Fake classification system.
- Interactive web application.
- Model evaluation and accuracy report.
- Project documentation and demonstration video.

## Limitations

Predictions from deep learning models are not definitive proof of media authenticity. Model performance can vary depending on image quality, manipulation techniques and the datasets used during evaluation.

This project is intended for educational and experimental purposes.

## Acknowledgements

Developed as part of the Tinkering Lab project.

Original repository: https://github.com/priyanshi-717/Deepfake-Detector-TL
