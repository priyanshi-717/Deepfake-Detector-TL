import cv2
import numpy as np
import mediapipe as mp
import os
import matplotlib.pyplot as plt

def load_image(image_path):   
    # Read image using OpenCV
    img = cv2.imread(image_path)
    # Check whether image was loaded successfully
    if img is None:
        raise ValueError("Image could not be loaded!")
    # Convert BGR to RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img_rgb

def detect_and_extract_faces(img_rgb):
    # Get image dimensions
    image_height, image_width, _ = img_rgb.shape
    # Path of the downloaded model
    model_path = os.path.join(
        "models",
        "blaze_face_short_range.tflite"
    )
    # Configure MediaPipe Face Detector
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=model_path
        ),
        min_detection_confidence=0.5
    )
    # Convert NumPy image into MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=img_rgb
    )
    faces = []
    boxes = []
    # Create detector and detect faces
    with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
        results = detector.detect(mp_image)
        for detection in results.detections:
            # Get bounding box
            bounding_box = detection.bounding_box
            face_x = bounding_box.origin_x
            face_y = bounding_box.origin_y
            face_width = bounding_box.width
            face_height = bounding_box.height

            # Add padding around the face
            padding_x = int(face_width * 0.15)
            padding_y = int(face_height * 0.15)

            x1 = max(0, face_x - padding_x)
            y1 = max(0, face_y - padding_y)
            x2 = min(image_width, face_x + face_width + padding_x)
            y2 = min(image_height, face_y + face_height + padding_y)

            # Extract face
            face = img_rgb[y1:y2, x1:x2]
            faces.append(face)
            boxes.append((x1, y1, x2, y2))
    return faces, boxes
