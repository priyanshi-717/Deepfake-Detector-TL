# Deepfake Detection System — Week 3

**Contributor:** Gandla Anirudh  
**Enrollment Number:** 25116035  
**Institution:** IIT Roorkee

## Project Overview

An AI-powered deepfake detection web application that analyses images and short videos to identify potentially manipulated human faces using MediaPipe and pretrained Vision Transformer classifiers.

Week 3 extends the image-based MVP developed in Week 2 to support video detection, configurable frame sampling, multiple aggregation strategies, automated dataset evaluation and performance visualization.

## Features

- Image and video deepfake detection.
- Automatic face detection and extraction.
- Multiple-face analysis.
- Uniform video frame sampling.
- Adjustable sampling from 5 to 30 frames.
- Three configurable video aggregation strategies.
- Realism and Deepfake model scores.
- Interactive frame-wise score visualization.
- Full-image and cropped-face comparison.
- Handling of invalid inputs and inconclusive predictions.
- Automated dataset evaluation.
- Pretrained classifier and aggregation strategy comparison.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| OpenCV | Video processing and frame extraction |
| MediaPipe BlazeFace | Face detection |
| PyTorch | Deep learning inference |
| Hugging Face Transformers | Pretrained ViT classifiers |
| Pillow | Image format conversion |
| NumPy | Numerical operations |
| Streamlit | Web application |
| Matplotlib | Evaluation visualizations |

## System Architecture

```text
Input Image / Video
        |
        v
Uniform Frame Sampling (Video)
        |
        v
MediaPipe Face Detection
        |
        v
Face Extraction and Preprocessing
        |
        v
Vision Transformer Classifier
        |
        v
Frame-Level Deepfake Scores
        |
        v
Video-Level Score Aggregation
        |
        v
Prediction and Visualization
```

The image detection mode also compares full-image and cropped-face predictions.

## Pretrained Models

Two pretrained classifiers were evaluated:

- Model 1: `prithivMLmods/Deep-Fake-Detector-v2-Model`
- Model 2: `hamzenium/ViT-Deepfake-Classifier`

Model 1 was retained for the web application because it demonstrated comparatively better recall, accuracy and F1-score on the evaluation dataset.

## Project Structure

```text
week3/
├── app.py
├── classifier.py
├── classifier_v2.py
├── face_detector.py
├── video_processor.py
├── blaze_face_short_range.tflite
├── evaluate.py
├── evaluate_v2.py
├── analyse_results.py
├── compare_inputs.py
├── compare_models.py
├── compare_aggregation.py
├── threshold_analysis.py
├── final_metrics.py
├── plot_results.py
├── evaluation_results.csv
├── evaluation_results_v2.csv
├── aggregation_results.csv
├── evaluation_plots/
│   ├── confusion_mean.png
│   ├── confusion_maximum.png
│   ├── confusion_top_3