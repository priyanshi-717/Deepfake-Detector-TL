from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import torch
import cv2 as cv
import numpy as np
from video_to_face_detection import detect_faces, crop_face

MODEL_ID = "hamzenium/ViT-Deepfake-Classifier"                   #importing the model
model = AutoModelForImageClassification.from_pretrained(MODEL_ID).eval()
processor = AutoImageProcessor.from_pretrained(MODEL_ID)

def classify(face_bgr):
    rgb = cv.cvtColor(face_bgr, cv.COLOR_BGR2RGB)          #model uses RGB
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")  #converting to the size that model uses
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0]                          #converting to normalised probability from logits 
    return {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}
    
def make_scorer(model_id, fake_label):
    proc = AutoImageProcessor.from_pretrained(model_id)
    mdl = AutoModelForImageClassification.from_pretrained(model_id).eval()
    def score(face_bgr):
        rgb = cv.cvtColor(face_bgr, cv.COLOR_BGR2RGB)
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt")
        with torch.no_grad():
            probs = torch.softmax(mdl(**inputs).logits, dim=1)[0]
        label_to_index = {v: k for k, v in mdl.config.id2label.items()}
        return float(probs[label_to_index[fake_label]])
    return score
    


def process_image(bgr,detector):  #function that takes in image and gives out results and labels about all faces in that photo
    results = [] 
    dets = detect_faces(bgr,detector)
    for det in dets:
        face,box = crop_face(bgr,det)
        if face.size == 0 :             #handling no face case
            continue
        scores = classify(face)             
        label = "Deepfake" if scores["fake"] > scores["real"] else "Real"
        results.append({"face": face, "box": box, "scores": scores, "label": label})
    return results
