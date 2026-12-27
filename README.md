

# Deepfake Detector using Transfer Learning

An image-based deepfake detection system that combines face detection with a fine-tuned Vision Transformer (ViT) classifier.

## Project Overview

This project was developed in two stages:

- **Week 1 – Image and Video Processing:** Image preprocessing, video frame extraction, and face detection using MediaPipe.
- **Week 2 – Deepfake Classification:** Transfer learning using a Vision Transformer to classify detected faces as REAL or FAKE.

Week 2 extends the Week 1 face-detection pipeline rather than replacing it.

## Features

- Upload an image through a Streamlit web interface.
- Detect faces using MediaPipe.
- Extract individual face crops.
- Classify each detected face as REAL or FAKE.
- Display confidence scores for both classes.
- Support images containing multiple faces.
- Handle invalid images and images with no detected faces.

## Technologies Used

- Python
- OpenCV
- MediaPipe
- PyTorch
- Hugging Face Transformers
- Vision Transformer (ViT)
- Streamlit
- NumPy
- Pillow

## Project Structure

```text
Deepfake-Detector-TL/
│
├── app.py
├── evaluate_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── ivf/
│   ├── image/
│   │   └── image_basics.py
│   ├── video/
│   │   └── video_basics.py
│   └── face_detection/
│       ├── face_detection.py
│       └── blaze_face_full_range.tflite
│
├── models/
│   └── deepfake_classifier.py
│
└── evaluation_dataset/
    ├── fake/
    └── real/
```

**Note:** The trained model checkpoint and evaluation images are stored locally and are not included in Git.

## Model Information

The project uses a fine-tuned Vision Transformer based on the Hugging Face model:

`desireemcv/vit-face-real-vs-fake`

The classifier predicts two classes:

- `FAKE` – Label 0
- `REAL` – Label 1

The model returns confidence scores for both classes using softmax probabilities.

Place the trained model checkpoint in:

```text
models/best_deepfake_model/
```

The folder should contain the model configuration, image processor configuration, and model weights.

## Installation

Clone the repository and enter the project directory.

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Streamlit Application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Upload an image to view face detection, extracted face crops, predictions, and confidence scores.

## Model Evaluation

The optional evaluation script uses images arranged as follows:

```text
evaluation_dataset/
├── fake/
└── real/
```

Run:

```bash
python evaluate_model.py
```


## Application Screenshots

The following screenshots demonstrate the working Streamlit application and its deepfake detection results.

### 1. Application Interface
![Deepfake Detector Application](screenshots/01_application_interface.png)

### 2. Face Detection and Extraction
![Face Detection](screenshots/02_face_detection.png)

### 3. Deepfake Classification Results
![Prediction Results](screenshots/03_prediction_results.png)

The application displays individual face predictions along with REAL and FAKE confidence scores.



## Current Scope and Limitations

- The Streamlit MVP currently supports image-based deepfake classification.
- Images without detectable faces are handled with an appropriate warning.
- Multiple detected faces are classified individually.
- Confidence scores represent model predictions and do not guarantee authenticity.
- Video frame extraction and processing are part of the Week 1 foundation; end-to-end video deepfake classification is not yet implemented.





