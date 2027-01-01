# Deepfake Detector

A computer vision and deep learning web application that detects faces in images and short videos, crops them using MediaPipe, and classifies each face as **Real** or **AI-Manipulated** with confidence scores using a pre-trained Vision Transformer from Hugging Face.

## Project Structure

```text
├── app.py                  # Streamlit Image Deepfake Detector web app (Week 2)
├── requirements.txt        # Project dependencies
├── screenshots/            # Sample outputs and web app screenshots
└── src/
    ├── __init__.py
    ├── image_basics.py     # Week 1: OpenCV operations & PyTorch tensor conversion
    ├── extract_faces.py    # Week 1: Video frame extraction, bounding boxes & face cropping
    └── classifier.py       # Week 2: Pre-trained ViT inference (logits -> softmax)

Week 1:
Input Image / Video → Frame Extraction (1 FPS / fixed step) → MediaPipe BlazeFace Detection → Bounding Box Annotation & Padded Face Cropping → Saved Outputs
Week 2:
Uploaded Image → Input Validation → MediaPipe Face Detection & Cropping → ViT Preprocessing (224×224 RGB) → PyTorch Inference (Logits → Softmax) → Real vs. AI-Manipulated Confidence Scores

