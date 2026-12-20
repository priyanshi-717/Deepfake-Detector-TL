#HOW TO USE
'''
Upload deepfake_utils.py to your Colab runtime and simply execute:

from deepfake_utils import *

if from GitHub:
!wget -q -O deepfake_utils.py https://raw.githubusercontent.com/Sahilinsan186/Deepfake-Detector-TL/feature/24118060-SAHIL_INSAN/deepfake_utils.py
from deepfake_utils import *

Examples of usage:
image = cv2.imread("image.jpg")
result = detect_faces(image, full_detector)
crops = crop_faces(image, result.detections)
show_faces(crops, "Detected Faces")
frames = extract_frames("video.mp4")
show_frames(frames, "Extracted Frames")
frames = extract_frames("video.mp4")
crops = crop_video_faces(frames, full_detector)
show_faces(crops, "Video Face Crops")

#Custom detection confidence:
detector = create_detector("full", confidence=0.3)
'''




import importlib.util
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

requirements = {"cv2": "opencv-python", "mediapipe": "mediapipe",
                "matplotlib": "matplotlib", "numpy": "numpy"}
missing = [package for module, package in requirements.items()
           if importlib.util.find_spec(module) is None]
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

import cv2
import mediapipe as mp
import matplotlib.pyplot as plt
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_DIR = Path(__file__).resolve().parent / "detector_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# FOR IMAGES

#create only when you want to change the confidence of face detections
def create_detector(detector_range="full", confidence=0.5):
    if detector_range not in ("short", "full"):
        raise ValueError("detector_range must be short or full")
    name = f"blaze_face_{detector_range}_range"
    path = MODEL_DIR / f"{name}.tflite"
    if not path.exists() or path.stat().st_size == 0:
        url = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
               f"{name}/float16/1/{name}.tflite")
        temporary = path.with_suffix(".tmp")
        urlretrieve(url, temporary)
        temporary.replace(path)
    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_path=str(path)),
        min_detection_confidence=confidence)
    return vision.FaceDetector.create_from_options(options)

short_detector = create_detector("short")
full_detector = create_detector("full")

def detect_faces(image, detector=full_detector):
    """Return MediaPipe detection result from a BGR image."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

'''
image = cv2.imread("image.jpg")
result = detect_faces(image, full_detector)
detections=result.detections
drawn_faces = draw_faces(image, detections)
'''

def draw_faces(image, detections):

    output = image.copy()
    height, width = image.shape[:2]
    for detection in detections:

        box = detection.bounding_box

        margin_x = int(0.10 * box.width)
        margin_y1 = int(0.25 * box.height)
        margin_y2 = int(0.10 * box.height)

        x1 = max(0, box.origin_x - margin_x)
        y1 = max(0, box.origin_y - margin_y1)

        x2 = min(width, box.origin_x + box.width + margin_x)
        y2 = min(height, box.origin_y + box.height + margin_y2)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    return output

'''
image = cv2.imread("image.jpg")
result = detect_faces(image, full_detector)
detections=result.detections
cropped_faces_list = crop_faces(image, detections)
'''

def crop_faces(image, detections):

    crops = []

    height, width = image.shape[:2]

    for detection in detections:

        box = detection.bounding_box

        margin_x = int(0.10 * box.width)
        margin_y1 = int(0.25 * box.height)
        margin_y2 = int(0.10 * box.height)

        x1 = max(0, box.origin_x - margin_x)
        y1 = max(0, box.origin_y - margin_y1)

        x2 = min(width, box.origin_x + box.width + margin_x)
        y2 = min(height, box.origin_y + box.height + margin_y2)

        face = image[y1:y2, x1:x2]

        if face.size > 0:
            crops.append(face)

    return crops

def show_faces(face_crops, title):

    if len(face_crops) == 0:
        print("No faces detected.")
        return

    cols = min(5, len(face_crops))
    rows = (len(face_crops) + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(3 * cols, 3 * rows),
        squeeze=False
    )

    for i, face in enumerate(face_crops):

        ax = axes[i // cols, i % cols]
        print(face.size)
        ax.imshow(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        ax.axis("off")

    for i in range(len(face_crops), rows * cols):
        axes[i // cols, i % cols].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()

#FOR VIDEOS


def get_video_info(video_path):
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return {"fps": fps, "total_frames": total_frames,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "duration": total_frames / fps if fps > 0 else 0}
    finally:
        cap.release()

def extract_frames(video_path, interval_seconds=1.0):
    """Sample BGR frames at approximately the specified interval."""
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")
        interval = max(1, round(fps * interval_seconds))
        frames = []
        frame_number = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_number % interval == 0:
                frames.append(frame)
            frame_number += 1
        return frames
    finally:
        cap.release()

def show_frames(frames, title):

    if len(frames) == 0:
        print("No frames extracted.")
        return

    cols = min(4, len(frames))
    rows = (len(frames) + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(4 * cols, 4 * rows),
        squeeze=False
    )

    for i, frame in enumerate(frames):

        ax = axes[i // cols, i % cols]

        ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Frame {i + 1}")
        ax.axis("off")

    for i in range(len(frames), rows * cols):
        axes[i // cols, i % cols].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()



def crop_video_faces(frames, detector=full_detector):
    crops = []
    for frame in frames:
        result = detect_faces(frame, detector)
        crops.extend(crop_faces(frame, result.detections))
    return crops

def show_faces(face_crops, title):

    if len(face_crops) == 0:
        print("No faces detected.")
        return

    cols = min(5, len(face_crops))
    rows = (len(face_crops) + cols - 1) // cols

    fig, axes = plt.subplots(
        rows, cols,
        figsize=(3 * cols, 3 * rows),
        squeeze=False
    )

    for i, face in enumerate(face_crops):

        ax = axes[i // cols, i % cols]
        print(face.size)
        ax.imshow(cv2.cvtColor(face, cv2.COLOR_BGR2RGB))
        ax.axis("off")

    for i in range(len(face_crops), rows * cols):
        axes[i // cols, i % cols].axis("off")

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()
