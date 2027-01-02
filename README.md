# Deepfake Detector

An AI-powered Deepfake Detection Web Application developed as part of the Tinkering Lab Winter Project 2026 at IIT Roorkee.

The application allows users to upload images, detects and extracts faces, and classifies each detected face as **Real or Fake** using a pretrained Vision Transformer model.

The project is developed using Python, OpenCV, MediaPipe, PyTorch, Hugging Face Transformers and Streamlit.

## Project Overview

The main objective of this project is to develop an image-based deepfake detection system that can identify AI-generated or manipulated faces.

The application follows this pipeline:

**Image Upload → Face Detection → Face Cropping → Image Preprocessing → Deepfake Classification → Prediction and Confidence Scores**

## Week 1: Image and Video Processing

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
- Normalizing pixel values between 0 and 1.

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

## Week 2: Pretrained Model and Image Detection MVP

In the second phase, I integrated a pretrained deepfake classification model and developed an interactive Streamlit application.

### 1. Pretrained Model Integration

The project uses the following Hugging Face model:

**Model:** `buildborderless/CommunityForensics-DeepfakeDet-ViT`

[View Model on Hugging Face](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT)

Model details:
- Architecture: Vision Transformer (ViT-Small).
- Framework: Hugging Face Transformers and PyTorch.
- Input resolution: 384 × 384.
- Output: Single classification logit.
- Activation function: Sigmoid.
- Purpose: Detection of AI-generated images.

The pretrained model is loaded using `AutoImageProcessor` and `AutoModelForImageClassification`.

No model training or fine-tuning is performed in the current implementation.

### 2. Deepfake Classification

The classification process involves:

1. Converting the extracted face into RGB format.
2. Preprocessing the image using the model's image processor.
3. Passing the processed image through the pretrained model.
4. Obtaining the output logit.
5. Applying the sigmoid function to calculate the fake probability.
6. Calculating the real probability.
7. Displaying the final prediction and confidence scores.

The probabilities are calculated as:

fake_probability = torch.sigmoid(outputs.logits).item()

real_probability = 1 - fake_probability

The final prediction is determined using a threshold of 0.5.

### 3. Integrated Image Detection Pipeline

The complete pipeline works as follows:

1. The user uploads an image.
2. The image is converted into RGB format.
3. MediaPipe detects faces in the uploaded image.
4. Bounding box coordinates are obtained for each detected face.
5. Individual faces are cropped from the original image.
6. Each cropped face is passed to the pretrained classification model.
7. The application displays the prediction and confidence scores for every detected face.

### 4. Streamlit Web Application

An interactive web application has been developed using Streamlit.

Features:
- Upload JPG, JPEG and PNG images.
- Display the original uploaded image.
- Detect and extract multiple faces.
- Display individual face crops.
- Classify each detected face separately.
- Display Real and Fake confidence scores.
- Handle images without detectable faces.
- Handle invalid image uploads.

## Technologies and Libraries Used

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

## Repository Structure

Deepfake-Detector-TL/
│
├── models/
│   └── blaze_face_short_range.tflite
│
├── samples/
│   ├── images/
│   ├── videos/
│   └── test_models/
│
├── outputs/
│   ├── frames/
│   └── faces/
│
├── screenshots/
│
├── image_processing.py
├── numpy_basics.py
├── tensor_basics.py
├── image_tensor.py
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
└── README.md

## Installation and Setup

### 1. Clone the repository


git clone <your-repository-url>
cd Deepfake-Detector-TL


### 2. Install dependencies

python -m pip install -r requirements.txt

### 3. Run the application

python -m streamlit run app.py

The application will open in your browser.

### 4. Upload an image

- Select a JPG, JPEG or PNG image.
- The application detects faces.
- Each detected face is extracted and classified.
- The prediction and confidence scores are displayed.

**Note:** The MediaPipe face detection model file must be present inside the `models/` directory.

The CommunityForensics model is downloaded automatically from Hugging Face when it is loaded for the first time.
## Model Exploration and Selection

Before selecting the final model, we explored and tested multiple pretrained deepfake detection models available on Hugging Face.

### Models Explored

1. **Hamzenium ViT Deepfake Classifier** (`hamzenium/ViT-Deepfake-Classifier`)
   - Loaded and tested the pretrained model using sample images.
   - Observed that it could classify some images incorrectly, including AI-generated images being predicted as real.
   - This helped us understand that model predictions can vary depending on the images and data used.

2. **CommunityForensics Deepfake Detector** (`buildborderless/CommunityForensics-DeepfakeDet-ViT`)
   - Loaded and tested the pretrained ViT-based model.
   - Tested its inference pipeline and confidence-score calculation.
   - It produced more promising results on our initial test samples.

### Final Model Selection

After exploring these alternatives, we selected the **CommunityForensics Deepfake Detector** for the current MVP.

The selection was based on our initial experiments and observed predictions, rather than relying only on reported performance or model descriptions.

The model is currently used for inference only. We have not trained or fine-tuned it ourselves.
## Testing and Observations

The application has been tested with different types of images.

| Test Case | Observation |
|---|---|
| Image containing one face | Face detected and classified successfully |
| Image containing multiple faces | Individual faces detected and classified |
| Image without a face | Appropriate warning displayed |
| Invalid image | Error handled without application crash |
| Genuine photographs | Tested successfully |
| AI-generated photographs | Classification tested using the pretrained model |

### Model Observations

During testing, the CommunityForensics model showed better results on our selected AI-generated image samples than the previously tested Hamzenium model.

However, the model's performance may vary depending on the image source, generation technique, image quality and type of manipulation.

The confidence scores represent the model's predicted probabilities and should not be interpreted as guaranteed accuracy.

## Current Limitations

- The current application supports image-based detection only.
- Video-based deepfake classification has not yet been integrated into the Streamlit application.
- The current implementation uses a single pretrained model.
- The model may not reliably detect every type of face swap or manipulation.
- Performance on unseen AI-generation techniques requires further evaluation.
- The model has not been fine-tuned on a custom dataset.

## Next Steps

- Extend the application to support video-based deepfake detection.
- Extract and classify faces from multiple video frames.
- Study CNNs, Vision Transformers and transfer learning.
- Explore fine-tuning pretrained models using labelled datasets.
- Compare different pretrained deepfake detection models.
- Evaluate model performance using appropriate test datasets.
- Improve the overall detection pipeline.

## Project Goal

The long-term goal is to develop a complete Deepfake Detection Web Application that can analyse images and short videos, detect suspicious faces and identify AI-generated or manipulated content.

This project is an ongoing learning and development effort.