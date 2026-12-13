# Deepfake Detection – Image and Video Analyzer

## Project Overview

This project aims to detect potentially manipulated images and videos using computer vision and deep learning.

## Week 1 – Video Preprocessing

### Implemented Features

- Load a sample video using OpenCV.
- Extract frames automatically at regular intervals.
- Detect faces in extracted frames using MediaPipe.
- Crop and save detected faces for further analysis.

### Libraries Used

- Python
- OpenCV
- MediaPipe
- Matplotlib

### How to Run

1. Install the required libraries:

   `pip install opencv-python mediapipe matplotlib`

2. Open `week1.ipynb` in Jupyter Notebook.
3. Place a video named `sample_video.mp4` in the project directory.
4. Run the notebook cells in order.
5. Extracted frames will be saved in `output_frames/`.
6. Cropped faces will be saved in `output_faces/`.

**Note:** The MediaPipe face detector model is downloaded automatically on the first run, so an internet connection is required.

## Future Work

- Integrate a pretrained deepfake classification model.
- Analyze images and videos for potential manipulation.
- Develop a user-friendly interface using Streamlit.
- Evaluate the model's performance.

## Contributor

GitHub: rishabhsingh0770
:::