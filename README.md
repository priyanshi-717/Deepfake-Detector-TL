# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 📖 Detailed Description

AI-generated faces and deepfake videos are becoming increasingly common. This project aims to build a **Deepfake Detection System** that processes images and videos, extracts faces, and predicts whether the media is **Real or AI-Manipulated**, along with confidence scores.

The project follows a step-by-step approach, starting with image preprocessing and face extraction, followed by video frame processing and deepfake classification using pre-trained deep learning models.

The current implementation includes image preprocessing, MediaPipe-based face detection, video frame extraction using OpenCV, and image classification using the CommunityForensics ONNX model.

### 🎯 Pre-requisites & What You'll Learn

- **Pre-requisites:** Basic Python knowledge and an interest in AI and Computer Vision.
- **What You'll Learn:** Image and video processing with OpenCV, face detection and cropping using MediaPipe, working with pre-trained deep learning models, ONNX Runtime inference, and evaluating classification models using accuracy and confusion matrices.

### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations**
    - Set up Python, OpenCV, MediaPipe and PyTorch.
    - Learn how images are represented and processed.
    - Understand face detection and image preprocessing.
    - *Milestone:* Extract video frames and detect and crop faces.

- **Week 2 — Pre-Trained Detector MVP**
    - Explore pre-trained deepfake classification models.
    - Integrate a model for Real vs Fake image classification.
    - Implement image preprocessing and prediction confidence scores.
    - *Milestone:* Working image classification pipeline.

- **Week 3 — Video Processing & Model Evaluation**
    - Extend the pipeline to video frame extraction and face processing.
    - Experiment with different classification models.
    - Evaluate the selected model on real and AI-generated images.
    - Generate accuracy and confusion matrix reports.
    - *Milestone:* Integrated processing and classification components with initial evaluation results.

- **Week 4 — Polish, Deploy & Demo**
    - Develop an interactive Streamlit or Gradio interface.
    - Integrate image and video processing with classification.
    - Improve prediction reliability and test on larger datasets.
    - Document the complete pipeline and record a demo.
    - *Milestone:* End-to-end deepfake detection application.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics:** 3Blue1Brown — Neural Networks, PyTorch 60-Minute Blitz.
- **Pre-Trained Models:** Hugging Face documentation.
- **Face Extraction:** MediaPipe Face Detector.
- **Image and Video Processing:** OpenCV documentation.
- **Model Inference:** ONNX Runtime documentation.
- **Datasets:** Public real and AI-generated image datasets.

---

## Initial Proposed Methodology

### Objective

To develop an AI-based system that detects deepfake images and videos using deep learning and computer vision.

### Proposed Approach

1. Accept image or video input.
2. Extract video frames using OpenCV.
3. Detect and extract faces using MediaPipe.
4. Preprocess the extracted images.
5. Use pre-trained deep learning models to classify images as Real or Fake.
6. Display predictions with confidence scores.
7. Evaluate the classifier using real and AI-generated images.

### Technology Stack

- Python
- PyTorch
- Hugging Face
- OpenCV
- MediaPipe
- ONNX Runtime
- NumPy
- Pillow
- Streamlit / Gradio (planned interface)

### Expected Outcome

An interactive application that processes images and videos and identifies potentially manipulated visual content.

## Image Processing and Face Detection

### Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

### Image Processing

OpenCV is used for basic image loading, resizing and preprocessing.

The image processing pipeline prepares images for subsequent face detection and classification tasks.

### Face Detection

The project uses MediaPipe for face detection.

The face detection module:

- Loads an input image using OpenCV.
- Converts the image from BGR to RGB before MediaPipe processing.
- Detects faces using MediaPipe Face Detection.
- Converts normalized bounding-box coordinates into pixel coordinates.
- Crops and saves individual detected faces.
- Supports multiple faces in a single image.
- Handles cases where no face is detected.
- Saves processed face images and visualizations in the output directory.

### Run

Place an image containing one or more faces inside the sample image directory.

Run the following command from the project root:

```bash
python src/face_detection.py
```

The program detects faces, crops each detected face and saves the results in the processed image directory. It also saves a visualization of the detected faces.

If no face is found, the program prints a message and returns an empty list.

## Video Processing

Video processing is implemented using OpenCV and integrated with the face detection pipeline.

The video processing module:

- Reads the input video using OpenCV.
- Extracts frames at a fixed time interval.
- Applies face detection to the extracted frames.
- Crops and saves detected faces.
- Stores extracted frames and cropped faces in separate directories.
- Handles video capture release after processing.

### Testing

The pipeline was tested with a sample video:

- FPS: 25
- Total frames: 421
- Frames extracted: 17
- Faces detected: 17

The video frame extraction and face processing pipeline was successfully tested on the sample video.

## Deepfake Classification

### Initial Experiment: EfficientNet-B0

EfficientNet-B0 was initially explored as a deepfake classification model using PyTorch.

The model was configured for binary classification between Real and Fake images and tested using sample images.

During testing, the model produced unreliable predictions, including classifying genuine images as fake. Due to these observations, EfficientNet-B0 was not selected as the final classification model.

### CommunityForensics ONNX Model

Following further exploration, the CommunityForensics deepfake detection model was integrated using ONNX Runtime.

Model source:

[CommunityForensics Deepfake Detector](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT)

The model accepts preprocessed images and produces a single logit as its output.

The ONNX model is loaded using ONNX Runtime with the CPU execution provider.

### Image Preprocessing

Before passing an image to the model, the following preprocessing steps are performed:

1. Open the image and convert it to RGB.
2. Resize the image while preserving its aspect ratio, with the shorter dimension set to 440 pixels.
3. Apply a centre crop of 384 × 384 pixels.
4. Convert the image into a NumPy array.
5. Normalize the image using the model's mean and standard deviation.
6. Rearrange the image into channel-first format.
7. Add a batch dimension before model inference.

### Prediction

The model produces a logit, which is converted into a fake probability using the sigmoid function.

The real probability is calculated as:

```python
real_probability = 1 - fake_probability
```

A threshold of 0.5 is used to determine the predicted class.

The prediction function returns:

- Predicted label: Real or Fake.
- Real probability.
- Fake probability.

### Running the Model

After placing the ONNX model at the expected location:

```text
models/community_forensics.onnx
```

Run:

```bash
python src/test_community_model.py
```

The model weights are not included in the repository and must be downloaded separately from the model source.

## Model Evaluation

An evaluation script was developed to assess the CommunityForensics model using a collection of real and AI-generated images.

### Dataset Organization

The evaluation dataset is organized as follows:

```text
data/sample/image/
├── real/
└── fake/
```

The evaluation was performed on:

- 50 real images.
- 50 AI-generated images.
- 100 images in total.

### Running Evaluation

```bash
python src/evaluation_model.py
```

### Evaluation Results

The following results were obtained on the 100-image test subset:

| Metric | Result |
|---|---:|
| Total images | 100 |
| Correct predictions | 99 |
| Accuracy | 99% |
| Fake precision | 98% |
| Fake recall | 100% |
| Real precision | 100% |
| Real recall | 98.04% |

### Confusion Matrix

| Actual / Predicted | Real | Fake |
|---|---:|---:|
| Real | 50 | 0 |
| Fake | 1 | 49 |

The model correctly classified 99 out of 100 images in this evaluation.

These results are based on a limited test subset and do not establish generalization to other datasets or real-world deepfake videos.

## Current Progress

The following components have been implemented:

- Image loading and preprocessing using OpenCV.
- Face detection using MediaPipe.
- Face cropping and saving.
- Handling multiple faces and images without detected faces.
- Video frame extraction at fixed intervals.
- Integration of video processing with face detection.
- Initial experimentation with EfficientNet-B0.
- CommunityForensics ONNX model integration.
- Image preprocessing for model inference.
- Real/Fake prediction with confidence scores.
- Evaluation script for real and AI-generated images.
- Accuracy calculation and confusion matrix generation.

## Future Improvements

- Integrate deepfake classification directly into the video-processing pipeline.
- Aggregate frame-level predictions to classify complete videos.
- Evaluate the model on larger and more diverse datasets.
- Test the model on actual manipulated videos.
- Improve prediction reliability and generalization.
- Develop an interactive interface using Streamlit or Gradio.
- Deploy the application and prepare a demonstration.

## Acknowledgements

- [OpenCV](https://opencv.org/) for image and video processing.
- [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) for face detection.
- [ONNX Runtime](https://onnxruntime.ai/) for model inference.
- [CommunityForensics](https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT) for the deepfake classification model.