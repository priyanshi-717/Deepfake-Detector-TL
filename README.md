## Week 2: Streamlit Web Application

About the Application

In Week 2nd, a web application was developed using Streamlit for image-based deepfake detection. The application allows users to upload an image, detect faces, crop the detected face, and classify it using a pre-trained machine learning model.

Technologies and Libraries Used

- Python
- Streamlit
- OpenCV
- NumPy
- Pillow (PIL)
- Hugging Face Transformers


Pre-trained Classification Model

Model: "dima806/deepfake_vs_real_image_detection"

This pre-trained model is used to classify cropped face images into Real and Fake categories and generate prediction confidence scores.

Face Detection Model

Model: "face_detection_yunet_2023mar.onnx"

OpenCV YuNet is used to detect faces in the uploaded image.

Application Features

- Upload an image through the Streamlit interface.
- Display the uploaded image.
- Detect faces using OpenCV YuNet.
- Crop the detected face.
- Pass the cropped face to the pre-trained classification model.
- Display Real and Fake prediction confidence scores.

Application Workflow

1. The user uploads an image.
2. The uploaded image is converted into RGB format.
3. OpenCV converts the image into BGR format for face detection.
4. YuNet detects faces in the image.
5. The detected face is cropped.
6. The cropped face is passed to the pre-trained classifier.
7. The application displays the prediction labels and confidence scores.

Installation and Setup

1. Install Dependencies

pip install -r requirements.txt

2. Run the Application

streamlit run app.py

The application will open in the browser.

Sample Predictions and Observations

The application was tested using different sample images.

For each image, the application displays:

- The uploaded image.
- The cropped face.
- Real prediction confidence score.
- Fake prediction confidence score.

Prediction scores may vary depending on the uploaded image.

Current Progress

- Streamlit application developed successfully.
- Image upload functionality implemented.
- Face detection and cropping integrated.
- Pre-trained classification model integrated.
- Real/Fake prediction scores displayed.

Limitations

- The current Streamlit application supports image-based detection.
- The displayed confidence scores are model predictions, not verified accuracy.
- Further testing on labelled datasets is required to evaluate model performance.

Future Improvements

- Add video detection functionality to the web application.
- Improve the user interface.
- Evaluate model performance using a larger labelled dataset.