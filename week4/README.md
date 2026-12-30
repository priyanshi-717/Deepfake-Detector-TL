# Deepfake Detection — Week 4: Deployment and Demo

## Overview
An end-to-end Streamlit application that analyzes images and short videos for possible deepfake manipulation using MediaPipe and a pretrained Vision Transformer (ViT).

## Live Application
[Open the deployed app](https://anirudh-deepfake-detector.streamlit.app/)

## Demo Video
[Watch the demonstration](https://drive.google.com/drive/folders/1ho3N6wypB-Hm-PJ160kCUf-QDOBU5x1o?usp=sharing)

## Pipeline
1. Upload and validate an image or video.
2. Sample frames from videos using OpenCV.
3. Detect and crop faces using MediaPipe BlazeFace.
4. Classify images or faces using a pretrained ViT.
5. Aggregate video scores and display the results.

## Evaluation
Evaluated on 106 videos (53 real and 53 fake).

| Aggregation | Accuracy |
|---|---:|
| Mean | 51.89% |
| Maximum | 57.55% |
| Top-3 mean | 52.83% |

Maximum aggregation correctly classified 61 of 106 videos. Four videos were inconclusive, and 22 of 53 manipulated videos were detected.

## Run Locally
From the week4 directory:

    pip install -r requirements.txt
    streamlit run app.py

## Limitations and Future Work
The application is an experimental prototype, not proof of media authenticity. Model scores are not calibrated probabilities. Future work includes diverse datasets, fine-tuning, temporal analysis and independent evaluation.

## Credits
- MediaPipe BlazeFace short-range face detector
- Hugging Face Transformers and pretrained ViT classifiers
- OpenCV, PyTorch and Streamlit
