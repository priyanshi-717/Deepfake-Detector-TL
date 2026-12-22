# Deepfake Detector

An AI-based project focused on detecting manipulated images and videos using computer vision and deep learning techniques.

## Project Overview

With the increasing realism of AI-generated faces and manipulated videos, identifying deepfake content has become an important challenge.

This project aims to develop a Deepfake Detection System capable of analysing images and videos to distinguish between real and manipulated content.

The project follows a progressive approach, beginning with image and video processing, followed by face detection, deepfake classification, model evaluation, and application development.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/at3107-prog/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Implemented Features

### Week 1: Image and Video Processing

The first phase focuses on extracting frames from videos, detecting faces, and saving cropped face images.

**Processing Pipeline:**

Video Input → Frame Extraction → Face Detection → Face Cropping → Saved Face Images

#### 1. Video Frame Extraction

- Reads input videos using OpenCV.
- Extracts one frame per second.
- Supports processing multiple MP4 videos.
- Saves extracted frames in separate folders for each video.

#### 2. Face Detection

- Uses the YuNet face detection model.
- Detects faces in extracted video frames.
- Uses a confidence threshold of 0.8.
- Draws bounding boxes around detected faces.
- Handles frames where no face is detected.

#### 3. Face Cropping

- Crops detected faces from original frames.
- Keeps crop coordinates within image boundaries.
- Saves individual face images.
- Organises cropped faces into separate folders for each video.

## Running the Video Processing Pipeline

### 1. Add Input Videos

Place the input `.mp4` videos inside:

```text
data/test_videos/
```

### 2. Run Frame Extraction

```bash
python -m src.video_processing.extract_frames
```

### 3. Run Face Detection

```bash
python -m src.video_processing.detect_faces
```

### 4. Run Face Cropping

```bash
python -m src.video_processing.crop_faces
```

### Output Directory Structure

After successful execution, the generated files are organised as follows:

```text
data/
├── test_videos/
├── extracted_frames/
│   ├── sample/
│   └── sample2/
├── detected_faces/
│   ├── sample/
│   └── sample2/
└── cropped_faces/
    ├── sample/
    └── sample2/
```

## Sample Outputs

### Face Detection

The following screenshots demonstrate successful face detection on extracted video frames.

![Face detection sample 1](docs/screenshots/face_detection_sample.png)

![Face detection sample 2](docs/screenshots/face_detection_sample2.png)

### Cropped Face Images

The following screenshots show individual faces extracted from the original video frames.

![Cropped face sample 1](docs/screenshots/cropped_face_sample.png)

![Cropped face sample 2](docs/screenshots/cropped_face_sample2.png)

### Pipeline Execution

The terminal screenshot demonstrates the successful execution of the processing pipeline.

![Pipeline execution results](docs/screenshots/pipeline_terminal_results.png)

## Week 1 Results

The implemented pipeline was tested using two sample videos.

| Metric | Result |
|---|---:|
| Videos processed | 2 |
| Frames extracted | 30 |
| Faces detected | 20 |
| Cropped face images saved | 20 |

These results demonstrate the successful implementation of video frame extraction, face detection, and face cropping on the selected sample videos.

## Technology Stack

- **Programming Language:** Python
- **Computer Vision:** OpenCV
- **Face Detection:** YuNet
- **Numerical Processing:** NumPy
- **Image Processing:** Pillow
- **Deep Learning:** PyTorch
- **Application Development:** Streamlit

## Project Roadmap

### Week 1: Computer Vision Foundations

- Image and video processing.
- Video frame extraction.
- Face detection and cropping.
- Understanding image representations and CNN fundamentals.

**Milestone:** Video-to-face extraction pipeline implemented.

### Week 2: Deepfake Detection MVP

- Implement deepfake classification using deep learning.
- Develop image-based Real/Fake prediction.
- Integrate the trained model into an application.

### Week 3: Video Analysis and Model Evaluation

- Extend deepfake classification to video frames.
- Aggregate predictions across multiple frames.
- Evaluate model performance.
- Analyse model limitations and failure cases.

### Week 4: Deployment and Documentation

- Improve the application interface.
- Deploy the application.
- Document experimental results.
- Prepare the final project demonstration.

## Future Deliverables

- [ ] End-to-end image and video deepfake detection.
- [ ] Real/Fake classification with confidence scores.
- [ ] Interactive web application.
- [ ] Model evaluation and performance analysis.
- [ ] Deployment and project demonstration.

## Acknowledgements

Developed as part of the **IIT Roorkee Tinkering Lab Winter Projects 2026**.
