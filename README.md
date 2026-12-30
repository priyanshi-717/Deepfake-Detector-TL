# Deepfake Detector — Image and Video Analysis

## Project Overview

This project aims to develop a deepfake detection application capable of analysing images and short videos to identify potentially AI-manipulated facial content using computer vision and deep learning.

## Proposed Methodology

The proposed detection pipeline consists of the following stages:

1. Image and video input processing using OpenCV.
2. Automatic face detection and extraction.
3. Face preprocessing and tensor conversion.
4. Classification using pretrained deep learning models.
5. Frame-level prediction and temporal score aggregation for videos.
6. Result visualisation through an interactive web application.

## Proposed Extensions

- Comparison of CNN and Vision Transformer-based detectors.
- Temporal visualisation of suspicious video frames.
- Explainable AI for visual interpretation of predictions.
- Uncertainty-aware classification.
- Robustness evaluation under compression, blur and resolution changes.

## Technology Stack

- Python
- OpenCV
- NumPy
- PyTorch
- Hugging Face Transformers
- Streamlit
- Scikit-learn
- Matplotlib

## Evaluation Strategy

The detection pipeline will be evaluated using publicly available deepfake datasets. Performance will be assessed using accuracy, precision, recall, F1-score, confusion matrices and inference latency.

## Development Roadmap

- [ ] Development environment setup
- [ ] Image preprocessing
- [ ] Video frame extraction
- [ ] Face detection
- [ ] Pretrained model integration
- [ ] Video-level classification
- [ ] Model comparison
- [ ] Explainability and robustness evaluation
- [ ] Web application development
- [ ] Testing and deployment

## Developer

Devesh Yadav  
IIT Roorkee

## Project Status

Initial planning and development. The proposed methodology is subject to refinement based on experimental results.

Developed independently as part of Tinkering Lab Winter Projects 2026.