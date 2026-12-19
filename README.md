# Deepfake Detection Web App — Proposed Methodology
**Contributor:** Meghanachowdhary

## Overview
This project aims to detect AI-manipulated images and short videos using frame extraction, automated face cropping, and a pre-trained deep learning classifier.

## Planned Pipeline
1. **Frame & Face Extraction:** Use OpenCV to extract frames from videos and MediaPipe/MTCNN to detect and crop faces.
2. **Classification:** Pass cropped faces into a pre-trained CNN/Vision Transformer model from HuggingFace (`transformers` / PyTorch) to predict Real vs. Fake confidence scores.
3. **Web Interface:** Build an interactive UI using Streamlit so users can upload media and inspect predictions.

## Weekly Plan
- **Week 1:** Set up environment and implement video frame extraction + face cropping.
- **Week 2:** Integrate pre-trained HuggingFace model and build an image detection MVP in Streamlit.
- **Week 3:** Extend pipeline to videos, aggregate frame scores, and evaluate accuracy.
- **Week 4:** Deploy the app and finalize documentation.
