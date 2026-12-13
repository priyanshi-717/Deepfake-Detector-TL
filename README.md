# Deepfake Detector

**Name:** Vimal Kumar
**Enrollment No.:** 25114103

## Problem Statement
Detect whether a face image or video frame is real or deepfake (manipulated).

## Proposed Methodology
1. **Dataset:** FaceForensics++ / Celeb-DF / DFDC (public datasets, not uploaded to this repo)
2. **Preprocessing:** frame sampling from videos, face detection and cropping (MTCNN), resize and normalize
3. **Model:** transfer learning with a pretrained CNN (EfficientNet / Xception via `timm`), fine-tuned for binary classification (real vs fake)
4. **Training:** cross-entropy loss, Adam optimizer, data augmentation, train/val/test split
5. **Evaluation:** accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix
6. **Deployment (optional):** simple demo app for uploading an image or video and getting a prediction

## Tech Stack
Python, PyTorch, timm, OpenCV, scikit-learn, Matplotlib

## Timeline
- Week 1: dataset study and preprocessing
- Week 2: model training
- Week 3: evaluation and improvements
- Week 4: documentation and demo

## Setup
```bash
pip install -r requirements.txt
```
