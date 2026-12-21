# Deepfake Detector
# Deepfake Detection Image and Video Analyzer

## 1. Project Overview

The **Deepfake Detection Image and Video Analyzer** is a project focused on understanding image processing, video processing, and face detection as the foundation for building a deepfake detection system.

The current implementation focuses on:
- Basic image processing using OpenCV and NumPy.
- Extracting frames from videos.
- Detecting faces in video frames using MediaPipe.
- Cropping detected faces and saving them separately.
- Saving annotated frames with face bounding boxes.

**Note:** The current implementation performs face detection and preprocessing. It does not yet classify images or videos as real or fake.

## 2. Project Structure

```text
Deepfake-Detector-TL/
│
├── ivf/
│   │
│   ├── image/
│   │   └── image_basics.py
│   │
│   ├── video/
│   │   ├── video_processing.py
│   │   └── extracted_frames/
│   │
│   └── face_detection/
│       ├── face_detection.py
│       ├── blaze_face_full_range.tflite
│       ├── detected_faces/
│       └── annotated_frames/
│
├── README.md
└── .gitignore
```

## 3. Technologies Used

- **Python:** Main programming language.
- **OpenCV:** Image and video processing.
- **NumPy:** Image array operations.
- **MediaPipe:** Face detection.
- **Matplotlib:** Image visualization.
- **Tkinter:** Image file selection.
- **Git and GitHub:** Version control and project management.

## 4. Project Modules

### A. Image Processing

**File:** `ivf/image/image_basics.py`

This module processes an image selected from the local computer.

Operations include:
- Reading an image using OpenCV.
- Displaying image dimensions.
- Converting BGR images to RGB.
- Resizing images.
- Cropping selected regions.
- Normalizing pixel values.
- Displaying the processed image.

**Input:** An image selected from the computer.

**Supported formats:** JPG, JPEG, PNG (depending on the file picker configuration).

### B. Video Processing

**File:** `ivf/video/video_processing.py`

This module processes a video and extracts individual frames.

Operations include:
- Reading a video using OpenCV.
- Retrieving video properties such as FPS and frame count.
- Calculating video duration.
- Extracting frames from the video.
- Saving extracted frames in the output folder.

**Input:** A video file.

**Output folder:** `ivf/video/extracted_frames/`

### C. Face Detection and Cropping

**File:** `ivf/face_detection/face_detection.py`

This module detects faces in the extracted video frames using MediaPipe.

Operations include:
- Reading extracted video frames.
- Detecting one or multiple faces.
- Drawing bounding boxes around detected faces.
- Creating expanded face crops.
- Saving cropped face images.
- Saving annotated frames.
- Handling frames in which no face is detected.

**Input:** Images extracted from a video and stored in `ivf/video/extracted_frames/`.

**Output folders:**
- `ivf/face_detection/detected_faces/`
- `ivf/face_detection/annotated_frames/`

The MediaPipe face detection model is stored as `blaze_face_full_range.tflite`.

## 5. Installation and Requirements

Install the required Python libraries:

```bash
py -m pip install opencv-python numpy matplotlib mediapipe
```

Tkinter is generally included with standard Windows Python installations.

## 6. How to Run the Project

Run the scripts from the project root directory.

**Step 1: Image Processing**

```bash
py .\ivf\image\image_basics.py
```

Select an image when prompted.

**Step 2: Video Processing**

```bash
py .\ivf\video\video_processing.py
```

Select or provide a video according to the script's input method.

Extracted frames are saved in:

```text
ivf/video/extracted_frames/
```

**Step 3: Face Detection**

First, make sure video frames have been extracted.

Then run:

```bash
py .\ivf\face_detection\face_detection.py
```

The program processes the extracted frames and saves detected face crops and annotated frames.

## 7. Output

After successful processing, the project generates:

| Output | Description |
|---|---|
| Extracted frames | Individual frames obtained from a video |
| Detected faces | Cropped images containing detected faces |
| Annotated frames | Original frames with face bounding boxes |

## 8. Current Project Status

The current stage focuses on image and video processing fundamentals and face extraction.

Completed components:
- Basic image processing.
- Video frame extraction.
- MediaPipe-based face detection.
- Face cropping.
- Saving detected faces and annotated frames.

## 9. Future Improvements

- Integrate image and video selection into one interface.
- Improve face detection and cropping accuracy.
- Organize real and fake datasets.
- Prepare face images for machine learning.
- Explore CNN-based deepfake classification.
- Evaluate the model using appropriate performance metrics.

## 10. Conclusion

This project establishes the initial computer vision pipeline required for deepfake detection. It provides the foundation for future dataset preparation, model development, and real-versus-fake classification.

