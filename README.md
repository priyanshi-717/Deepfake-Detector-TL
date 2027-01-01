# Deepfake Detection (Image & Video Analyzer)

## Project Goal

I am building a web app that takes an uploaded image or short video, extracts faces frame-by-frame, and predicts whether the media is Real or AI-Manipulated along with confidence scores. Instead of training a large model from scratch, I plan to start with pre-trained HuggingFace deepfake classifiers and focus on building a clean, practical detection pipeline around them.

## Proposed Pipeline

```text
Input Image/Video -> Frame Sampler -> MediaPipe Face Crop -> Pre-trained Classifier -> Score Aggregator -> Streamlit UI
```

## Planned Tech Stack

- **Language:** Python
- **Image & Video Processing:** OpenCV
- **Face Detection & Cropping:** MediaPipe
- **Deepfake Classification:** PyTorch & HuggingFace Transformers
- **Web UI:** Streamlit

## Planned Experiments (Week 3)

Once the basic image and video pipeline works, I plan to compare a lightweight CNN-based detector against a Vision Transformer (ViT) on both clean and compressed video clips. I also want to explore adding Grad-CAM heatmaps so the app can highlight which facial regions (like eyes, mouth edges, or skin boundaries) triggered a fake prediction.

## Expected Edge Cases & Challenges

- **Multiple faces in a single frame:** Still deciding between scoring only the largest/primary face or flagging the media if any detected face looks fake.
- **Video compression artifacts:** Re-encoded videos (like WhatsApp or social media downloads) add blur and blockiness that can look like manipulation and cause false positives.
- **Inference speed in the web app:** Running a neural network on every frame of a 30 fps video is too slow on CPU, so I plan to sample N evenly spaced frames per video instead.

## Evaluation Plan

Accuracy alone can be misleading if a detector flags too many real videos as fake, so I plan to track:
- **False Positive Rate (FPR)** on real images/videos (especially compressed ones)
- **Inference Time per frame** to keep the Streamlit app responsive
- **Confusion Matrix & Accuracy** on a small benchmark subset (e.g., FaceForensics++ or Celeb-DF samples)

## 4-Week Milestone Checklist

- [ ] **Week 1:** Set up Python environment, extract frames with OpenCV, and crop faces with MediaPipe.
- [ ] **Week 2:** Hook up a pre-trained HuggingFace classifier and build the single-image Streamlit MVP.
- [ ] **Week 3:** Add video frame sampling, score aggregation, CNN vs. ViT comparison, and evaluation metrics.
- [ ] **Week 4:** Polish the UI, deploy to Streamlit Cloud or HuggingFace Spaces, and record a 2-minute demo video.
