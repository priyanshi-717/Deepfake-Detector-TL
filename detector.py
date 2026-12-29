import cv2
import numpy as np
from PIL import Image
import torch
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor, AutoModelForImageClassification

MODEL_ID = "prithivMLmods/Deep-Fake-Detector-v2-Model"


def load_models():
    """Downloads and loads both MediaPipe FaceDetector and the HuggingFace ViT classifier."""
    tflite_path = hf_hub_download(
        repo_id="litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range",
        filename="blaze_face_short_range.tflite",
    )
    base_options = python.BaseOptions(model_asset_path=tflite_path)
    options = vision.FaceDetectorOptions(
        base_options=base_options,
        min_detection_confidence=0.6,
    )
    face_detector = vision.FaceDetector.create_from_options(options)

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    classifier = AutoModelForImageClassification.from_pretrained(MODEL_ID)
    classifier.eval()

    return face_detector, processor, classifier


def detect_and_crop_faces(pil_image: Image.Image, face_detector, pad_ratio: float = 0.2):
    """Detects faces in a PIL image and returns a list of cropped PIL face images + bounding boxes."""
    img_rgb = np.array(pil_image.convert("RGB"))
    h, w, _ = img_rgb.shape

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
    result = face_detector.detect(mp_image)

    crops = []
    boxes = []
    for detection in result.detections:
        bbox = detection.bounding_box
        x, y, bw, bh = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

        pad_x = int(pad_ratio * bw)
        pad_y = int(pad_ratio * bh)

        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w, x + bw + pad_x)
        y2 = min(h, y + bh + pad_y)

        crop_arr = img_rgb[y1:y2, x1:x2]
        if crop_arr.size > 0:
            crops.append(Image.fromarray(crop_arr))
            boxes.append((x1, y1, x2, y2))

    return crops, boxes


def predict_face(face_pil: Image.Image, processor, classifier):
    """Runs the pre-trained ViT model on a single cropped face PIL image."""
    inputs = processor(images=face_pil.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        logits = classifier(**inputs).logits
        probs = torch.softmax(logits, dim=-1)[0]

    id2label = classifier.config.id2label
    scores = {id2label[i]: float(probs[i]) for i in range(len(probs))}
    pred_idx = int(torch.argmax(probs).item())
    pred_label = id2label[pred_idx]
    confidence = float(probs[pred_idx])

    return pred_label, confidence, scores