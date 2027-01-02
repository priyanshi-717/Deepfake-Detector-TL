# Deepfake Detector

An AI-powered Deepfake Detection Web Application developed as part of the Tinkering Lab Winter Project 2026 at IIT Roorkee.

The application allows users to upload images, detects and extracts faces, and classifies each detected face as **Real or Fake** using a pretrained Vision Transformer model.

The project is developed using Python, OpenCV, MediaPipe, PyTorch, Hugging Face Transformers, NumPy and Streamlit.

---

## Project Overview

The main objective of this project is to develop an image-based deepfake detection system that can identify AI-generated or manipulated faces.

The current application follows this pipeline:

**Image Upload → Face Detection → Face Cropping → Image Preprocessing → Deepfake Classification → Prediction and Scores**

---

# Week 1: Image and Video Processing

During the first phase, I focused on understanding the fundamentals of image processing, video processing, face detection and face extraction.

### 1. Image Processing

- Loading and displaying images using OpenCV.
- Understanding image dimensions, shape and pixel values.
- Converting images from BGR to RGB.
- Resizing and cropping images.

### 2. NumPy Basics

- Understanding how images are stored as NumPy arrays.
- Working with image shape and data types.
- Accessing pixel values.
- Creating simple images using NumPy.

### 3. PyTorch Basics

- Creating and working with tensors.
- Understanding tensor shapes and data types.
- Converting images into PyTorch tensors.
- Changing image dimensions from HWC to CHW.
- Normalizing pixel values.

### 4. Video Frame Extraction

- Loading videos using OpenCV.
- Getting video FPS and total frame count.
- Extracting frames at approximately one-second intervals.
- Saving extracted frames.

### 5. Face Detection

- Using MediaPipe Face Detector to detect faces in images.
- Getting bounding box coordinates of detected faces.
- Drawing bounding boxes around detected faces.
- Understanding detection confidence scores.

### 6. Face Cropping

- Extracting faces using bounding box coordinates.
- Ensuring that crops stay within image boundaries.
- Saving detected face images separately.

### 7. Face Extraction from Videos

- Reading videos frame by frame.
- Extracting frames at regular intervals.
- Detecting faces in extracted frames.
- Cropping and saving detected faces.

---

# Week 2: Pretrained Model and Image Detection MVP

In the second phase, I integrated a pretrained deepfake classification model and developed an interactive Streamlit application.

## 1. Pretrained Model Integration

The project uses the following Hugging Face model:

**Selected Model:** `buildborderless/CommunityForensics-DeepfakeDet-ViT`

Model details:

- Architecture: Vision Transformer (ViT).
- Framework: Hugging Face Transformers and PyTorch.
- Input resolution: 384 × 384.
- Output: Single classification logit.
- Activation used in the implementation: Sigmoid.
- Purpose: Deepfake detection.

Model link:

https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT

The pretrained model is loaded using:

- `AutoImageProcessor`
- `AutoModelForImageClassification`

No model training or fine-tuning is performed in the current implementation.

## 2. Deepfake Classification

The classification process involves:

1. Converting the extracted face into RGB format.
2. Preprocessing the image using the model's image processor.
3. Passing the processed image through the pretrained model.
4. Obtaining the output logit.
5. Applying the sigmoid function.
6. Calculating Real and Fake scores.
7. Displaying the final prediction.

The current implementation calculates:

```python
fake_probability = torch.sigmoid(outputs.logits).item()

real_probability = 1 - fake_probability
```

A threshold of 0.5 is used to determine the final prediction.

**Note:** These are model-derived scores and should not be interpreted as guaranteed accuracy.

## 3. Face Detection and Cropping

MediaPipe Face Detector is used to detect faces in the uploaded image.

The application:

- Detects faces using the MediaPipe Tasks API.
- Obtains bounding box coordinates.
- Extracts individual faces.
- Adds padding around detected faces.
- Keeps crop coordinates within image boundaries.

### Close-up Image Handling

The application also includes special handling for close-up images.

If the largest detected face occupies more than 50% of the image width or height, the application treats it as a close-up and uses the full image for classification.

This helps avoid unnecessarily tight crops in close-up images.

## 4. Integrated Image Detection Pipeline

The complete image pipeline works as follows:

1. The user uploads an image.
2. The image is converted into RGB format.
3. MediaPipe detects faces in the uploaded image.
4. Bounding box coordinates are obtained.
5. Individual faces are cropped from the original image.
6. Each processed face is passed to the pretrained classification model.
7. The application displays the prediction and scores for every processed face.

The standalone pipeline is implemented in `image_pipeline.py`.

## 5. Streamlit Web Application

An interactive web application has been developed using Streamlit.

### Features

- Upload JPG, JPEG, PNG and WebP images.
- Display the original uploaded image.
- Detect and extract multiple faces.
- Display individual face crops.
- Classify each processed face separately.
- Display Real and Fake scores.
- Show classification results using visual indicators.
- Handle images without detectable faces.
- Handle invalid or corrupted image uploads.
- Display errors if classification fails.

The application is implemented in `app.py`.

---

# Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image and video processing |
| NumPy | Image array operations |
| PyTorch | Deep learning inference |
| Torchvision | Computer vision utilities |
| MediaPipe | Face detection |
| Hugging Face Transformers | Loading pretrained classification model |
| Pillow | Image handling |
| Streamlit | Web application |

---

# Repository Structure

```text
Deepfake-Detector-TL/
│
├── models/
│   └── blaze_face_short_range.tflite
│
├── samples/
│   ├── images/
│   │   └── test.jpg
│   └── videos/
│       └── test.mp4
│
├── outputs/
│   ├── faces/
│   └── frames/
│
├── screenshots/
│   ├── 01_image_processing.png
│   ├── 02_face_detection.png
│   ├── fake_image.png
│   ├── home_page.png
│   ├── multiple_faces.png
│   └── real_image.png
│
├── image_processing.py
├── image_tensor.py
├── numpy_basics.py
├── tensor_basics.py
├── video_frames.py
├── face_detection.py
├── face_crop.py
├── video_face_extraction.py
│
├── inference.py
├── image_pipeline.py
├── app.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

# Installation and Setup

## 1. Clone the Repository

```bash
git clone https://github.com/krishy-hub/Deepfake-Detector-TL.git

cd Deepfake-Detector-TL
```

## 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

## 4. Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 5. Upload an Image

- Select a JPG, JPEG, PNG or WebP image.
- The application detects faces.
- Each processed face is classified.
- The prediction and scores are displayed.

**Important:**

- The MediaPipe face detection model file must be present inside the `models/` directory.
- The CommunityForensics model is downloaded automatically from Hugging Face when it is loaded for the first time.
- An internet connection is required for the initial download of the pretrained model.

---

# Model Exploration and Selection

Before selecting the final model, I explored and tested multiple pretrained deepfake detection models available on Hugging Face.

## 1. Hamzenium ViT Deepfake Classifier

Model: `hamzenium/ViT-Deepfake-Classifier`

- Loaded and tested the pretrained model using sample images.
- Observed that it could classify some images incorrectly, including AI-generated images being predicted as Real.
- This demonstrated that model predictions can vary depending on the images and data used.

## 2. dima806 Deepfake vs Real Image Detection

Model: `dima806/deepfake_vs_real_image_detection`

- Explored this model as another pretrained classification alternative.
- Used it during the initial model comparison process.

## 3. CommunityForensics Deepfake Detector

Model: `buildborderless/CommunityForensics-DeepfakeDet-ViT`

- Loaded and tested the pretrained ViT-based model.
- Tested its inference pipeline and score calculation.
- It produced more promising results on the initial test samples.

## Final Model Selection

After exploring these alternatives, I selected the **CommunityForensics Deepfake Detector** for the current MVP.

The selection was based on initial experiments and observed predictions rather than relying only on reported performance or model descriptions.

The selected model is currently used for inference only. No custom training or fine-tuning has been performed.

---

# Testing and Observations

The application has been tested with different types of images.

| Test Case | Observation |
|---|---|
| Image containing one face | Face detected and classified |
| Image containing multiple faces | Individual faces detected and processed |
| Close-up face image | Full image used for classification |
| Image without a detectable face | Appropriate warning displayed |
| Invalid or corrupted image | Error handled without application crash |
| Genuine photographs | Tested using the pretrained model |
| AI-generated photographs | Classification tested using the pretrained model |

## Model Observations

During initial testing, the CommunityForensics model showed more promising results on the selected AI-generated image samples than the previously tested Hamzenium model.

However:

- The model may produce incorrect predictions.
- Results may vary depending on image quality, generation technique and manipulation type.
- The displayed scores are model-derived estimates, not guaranteed accuracy.
- Testing on a limited number of samples does not establish general model performance.

---

# Current Limitations

- The current Streamlit application supports image-based detection only.
- Video-based deepfake classification has not yet been integrated into the application.
- The current implementation uses a single pretrained classification model.
- The model may not reliably detect every type of face swap or manipulation.
- Performance on unseen AI-generation techniques requires further evaluation.
- The model has not been fine-tuned on a custom dataset.
- Face detection may fail for some images depending on face size, angle, lighting and image quality.

---

# Next Steps

- Extend the application to support video-based deepfake detection.
- Extract and classify faces from multiple video frames.
- Study CNNs, Vision Transformers and transfer learning.
- Explore fine-tuning pretrained models using labelled datasets.
- Compare different pretrained deepfake detection models.
- Evaluate model performance using appropriate test datasets.
- Improve the overall detection pipeline.

---

# Project Goal

The long-term goal is to develop a complete Deepfake Detection Web Application that can analyse images and short videos, detect suspicious faces and identify AI-generated or manipulated content.

This project is an ongoing learning and development effort.