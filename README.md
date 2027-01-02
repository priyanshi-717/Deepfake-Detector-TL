# Deepfake Detector

A web application that classifies the face in an image or short video as **Real** or **AI-Manipulated** and reports a confidence score.

> **Status:** In development

## Table of Contents

- [Overview](#overview)
- [Planned Features](#planned-features)
- [Methodology](#methodology)
- [Tech Stack](#tech-stack)
- [Evaluation Plan](#evaluation-plan)
- [Roadmap](#roadmap)
- [Limitations](#limitations)

## Overview

AI-generated and manipulated faces are increasingly difficult to identify by eye and can be used to mislead people. This project builds an end-to-end detection pipeline using a pre-trained deep learning model, and studies where that model succeeds and where it fails.

## Planned Features

- Image and short video upload
- Automatic face detection and cropping
- Real / AI-Manipulated prediction with a confidence score
- Highlighting of suspicious video frames
- Comparison of two pre-trained models
- Heatmap showing the regions that influenced a prediction

## Methodology

1. **Input:** the user uploads an image or short video.
2. **Frame sampling:** frames are picked from the video.
3. **Face detection:** each face is located and cropped.
4. **Classification:** a pre-trained model scores each face.
5. **Aggregation:** frame scores are combined.
6. **Output:** the result and confidence score are displayed.

Images skip the frame sampling and aggregation steps.

## Tech Stack

| Purpose | Tool |
|---|---|
| Language | Python |
| Image and video processing | OpenCV |
| Face detection | MediaPipe |
| Classification | PyTorch, Hugging Face Transformers |
| Web interface | Streamlit |

## Evaluation Plan

The model will be tested on a small public dataset. Results will include accuracy, a confusion matrix, false positives and examples of failure cases.

## Roadmap

- [ ] Face extraction
- [ ] Image classification
- [ ] Video classification
- [ ] Evaluation report
- [ ] Deployment
- [ ] Demo video

## Limitations

Deepfake detectors can perform poorly on manipulation methods they were not trained on. Predictions should be treated as estimates, not proof.
