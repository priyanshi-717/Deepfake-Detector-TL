Deepfake Photo & Video Detection

About the Project

This project focuses on detecting deepfake images and videos using computer vision and pre-trained machine learning models.

Features

- Image loading and processing using OpenCV.
- Video uploading and frame extraction.
- Face detection using MTCNN.
- Face cropping from images and video frames.
- Real/Fake classification using a pre-trained model.

Libraries Used

- Python
- OpenCV
- MTCNN
- Hugging Face Transformers
- Pillow
- Google Colab
- Numpy
  

Pre-trained Model

"dima806/deepfake_vs_real_image_detection"

Workflow

1. Upload an image or video.
2. Extract frames from the uploaded video.
3. Detect faces using MTCNN.
4. Crop the detected faces.
5. Pass cropped faces to the pre-trained classifier.
6. Display Real/Fake prediction scores.

Current Progress

- Image processing implemented.
- Video frame extraction implemented.
- Face detection and cropping implemented.
- Pre-trained model inference implemented.
- Average video prediction scores calculated.

Note

The current implementation uses a pre-trained model. Further testing on labelled datasets is required to evaluate its performance reliably.
