\# Deepfake Detector



This is my work for the Tinkering Lab Winter Project 2026. I am currently working on building a Deepfake Detection Web App.



In this first phase, I have focused on learning the basics of image processing, video processing, face detection and face extraction using Python.



\## What I have worked on



\### 1. Image Processing

\- Loading and displaying images using OpenCV.

\- Understanding image dimensions, shape and pixel values.

\- Converting images from BGR to RGB.

\- Resizing and cropping images.



\### 2. NumPy Basics

\- Understanding how images are stored as NumPy arrays.

\- Working with image shape and data types.

\- Accessing pixel values.

\- Creating simple images using NumPy.



\### 3. PyTorch Basics

\- Creating and working with tensors.

\- Understanding tensor shape and data types.

\- Converting an image into a PyTorch tensor.

\- Changing image dimensions from HWC to CHW.

\- Normalizing pixel values between 0 and 1.



\### 4. Video Frame Extraction

\- Loading videos using OpenCV.

\- Getting video FPS and total frame count.

\- Extracting frames at approximately one-second intervals.

\- Saving the extracted frames.



\### 5. Face Detection

\- Using MediaPipe Face Detector to detect faces in images.

\- Getting the bounding box coordinates of detected faces.

\- Drawing bounding boxes around detected faces.

\- Understanding detection confidence scores.



\### 6. Face Cropping

\- Extracting faces using bounding box coordinates.

\- Making sure the crop stays within the image boundaries.

\- Saving detected face images separately.



\### 7. Face Extraction from Videos

\- Reading a video frame by frame.

\- Extracting frames at regular intervals.

\- Detecting faces in the extracted frames.

\- Cropping and saving the detected faces.



\## Technologies and Libraries Used



\- Python

\- OpenCV

\- NumPy

\- PyTorch

\- MediaPipe



\## Folder Structure



deepfake/

│

├── models/

│   └── blaze\_face\_short\_range.tflite

│

├── samples/

│   ├── images/

│   │   └── test.jpg

│   └── videos/

│       └── test.mp4

│

├── outputs/

│   ├── frames/

│   ├── faces/

│   ├── cropped.jpg

│   └── resized.jpg

│

├── image\_processing.py

├── numpy\_basics.py

├── tensor\_basics.py

├── image\_tensor.py

├── video\_frames.py

├── face\_detection.py

├── face\_crop.py

├── video\_face\_extraction.py

│

├── requirements.txt

└── README.md





\## How to Run



First, install the required libraries:

pip install -r requirements.txt





Make sure the sample image and video are present in their respective folders.



Run the Python files individually:

python image\_processing.py

python numpy\_basics.py

python tensor\_basics.py

python image\_tensor.py

python video\_frames.py

python face\_detection.py

python face\_crop.py

python video\_face\_extraction.py





\## Current Progress



I have completed the basic image and video processing tasks, learned the fundamentals of NumPy and PyTorch tensors, and implemented face detection and cropping using MediaPipe.



The video face extraction pipeline is also working, and the extracted frames and faces are being saved in the output folders.



\## Next Steps



\- Learn more about CNNs and Vision Transformers.

\- Explore pretrained models for deepfake detection.

\- Integrate a model that can classify images as Real or Fake.

\- Work towards building the complete web application.

&#x20;

\*\*Note:\*\* At this stage, the project performs face detection and extraction. Real/Fake classification has not been implemented yet.

