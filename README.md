# FaceCheck — Deepfake Detection System

FaceCheck is an image and video-based deepfake detection application developed using computer vision, deep learning and transfer learning.

**Live Application:** https://face-d.streamlit.app/

## Features

- Image and video upload
- Automatic face detection using MediaPipe
- Face cropping and preprocessing
- Deepfake classification using fine-tuned EfficientNetB0
- Individual face predictions and model confidence scores
- Video frame sampling and aggregated predictions
- Interactive Streamlit interface

## Detection Pipeline

**Input Image/Video → Frame Extraction (for videos) → Face Detection → Face Cropping → Preprocessing → EfficientNetB0 → Real/Fake Prediction**

For videos, predictions across detected faces in sampled frames are aggregated to obtain a video-level prediction.

## Model Architecture

- Backbone: EfficientNetB0 with ImageNet pretrained weights
- Input dimensions: 224 × 224 × 3
- Global Average Pooling
- Dense layers with 64 and 16 neurons
- Dropout regularization
- Sigmoid output layer
- Classification threshold: 0.5

The model was trained using a two-stage transfer learning approach involving frozen-backbone training followed by fine-tuning.

## Dataset

The model was trained using the FaceForensics cropped-face dataset available on Kaggle.

| Split | Images |
|---|---:|
| Training | 16,433 |
| Validation | 3,510 |
| Testing | 3,506 |
| Total | 23,449 |

Dataset splitting was performed at the video-folder level to reduce frame-level data leakage.

## Model Evaluation

Three trained model variants were compared on a common subset of 400 images.

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Baseline | 86.50% | 0.9534 |
| 4:3 weighted metric | 98.50% | 0.9980 |
| 4:2:1 weighted metric | 96.00% | 0.9996 |

The 4:3 model was selected for deployment based on its balanced classification performance.

### Additional Benchmark Results

| Evaluation | Samples | Accuracy |
|---|---:|---:|
| Original dataset test split | 3,506 images | 94.01% |
| Common model comparison subset | 400 images | 98.50% |
| Original dataset video-level evaluation | 21 videos | 100% |
| External image dataset (Afatwapas) | 100 images | 49.00% |
| FaceForensics++ C23 — multiple manipulation categories | 24 videos | 66.67% |
| FaceForensics++ C23 — selected categories | 40 videos | 95.00% |

### Selected Video Benchmark

| Category | Correct Predictions | Accuracy |
|---|---:|---:|
| Original | 20/20 | 100% |
| Deepfakes | 10/10 | 100% |
| DeepFakeDetection | 8/10 | 80% |

## Limitations

- Limited generalization to unseen datasets and manipulation techniques.
- Weak performance on Face2Face, FaceShifter, FaceSwap and NeuralTextures samples in the preliminary evaluation.
- Small external benchmark sample sizes.
- Potential source-video overlap between training data and FaceForensics++ benchmark samples has not been ruled out.
- Selected benchmark categories were chosen following preliminary evaluation and do not represent universal detection accuracy.
- Model confidence scores are not calibrated probabilities.

This application is an educational prototype and should not be used as a definitive tool for determining media authenticity.

## Technologies Used

- Python
- TensorFlow and Keras
- EfficientNetB0
- OpenCV
- MediaPipe
- NumPy
- Streamlit
- Git and GitHub

## Local Installation

```bash
pip install -r requirements.txt
streamlit run app.py
```

Ensure that `stage2_best_model.keras` is available in the project directory.

## Deployment

The application is deployed using Streamlit Community Cloud with GitHub-based source integration.

## Author

**Sahil Insan**  
Indian Institute of Technology Roorkee

Developed as part of the Deepfake Detector project.
