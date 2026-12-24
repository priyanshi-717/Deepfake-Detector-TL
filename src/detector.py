"""Week 2: image -> faces -> pre-trained deepfake classifier -> Real/Fake scores.

Run from the project root:
    python src/detector.py photo.jpg
    python src/detector.py photo1.jpg photo2.png --save outputs/week2

Every step is explained in notebooks/week2_classifier.ipynb.
Before importing this file, put src/ on the Python path (app.py does this).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

from face_pipeline import crop_face, detect_faces, load_detector

MODEL_ID = "dima806/deepfake_vs_real_image_detection"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"

# The model was trained on 256 x 256 face pictures where the picture is about
# 2.4 times as wide as the face box. Margin 1.4 makes our crops look the same
# (box x 2.4). Week 1's margin of 0.5 zoomed in too far, and the model then
# called almost every real face fake (see the notebook, Part D).
CROP_MARGIN = 1.4
MAX_SIDE = 1600          # bigger photos are shrunk first: faster, same faces
THRESHOLD = 0.5          # call a face fake when P(fake) is at least this


# ---------- 1. Reading an image safely ----------

def read_image(data):
    """Turn uploaded bytes (or a file path) into a BGR image. ValueError if it is not an image."""
    try:
        picture = Image.open(data)
        picture = ImageOps.exif_transpose(picture)      # phone photos store their rotation separately
        picture = picture.convert("RGB")                # PNG transparency, greyscale, CMYK -> RGB
    except Exception as error:
        raise ValueError(f"This file is not an image that can be opened ({error}).") from error

    image = cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR)
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return image


# ---------- 2. Cropping a face the way the model expects ----------

def model_crop(image_bgr, box):
    """Week 1's square crop, with the wider margin this model was trained on. Returns RGB."""
    return cv2.cvtColor(crop_face(image_bgr, box, margin=CROP_MARGIN), cv2.COLOR_BGR2RGB)


# ---------- 3. The pre-trained classifier ----------

class DeepfakeClassifier:
    """A Hugging Face image classifier that answers Real or Fake for face pictures."""

    def __init__(self, model_id=MODEL_ID, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)   # resize + normalise rules
        self.model = AutoModelForImageClassification.from_pretrained(model_id)
        self.model.eval().to(self.device)                                # predicting, not training

        # The model card decides which output number means what. Find them by name.
        labels = {name.lower(): index for index, name in self.model.config.id2label.items()}
        self.real_index = labels["real"]
        self.fake_index = labels["fake"]

    def predict(self, faces_rgb):
        """faces_rgb: list of RGB arrays. Returns one {"real", "fake"} probability pair per face."""
        if not faces_rgb:
            return []
        inputs = self.processor(images=[Image.fromarray(f) for f in faces_rgb], return_tensors="pt")
        with torch.inference_mode():
            logits = self.model(**inputs.to(self.device)).logits        # raw scores, shape (faces, 2)
        probabilities = logits.softmax(dim=-1).cpu()                     # each row now adds up to 1
        return [{"real": row[self.real_index].item(), "fake": row[self.fake_index].item()}
                for row in probabilities]


# ---------- 4. Everything together ----------

def verdict(probabilities, threshold=THRESHOLD):
    """Label and confidence for one face."""
    if probabilities["fake"] >= threshold:
        return "AI-Manipulated", probabilities["fake"]
    return "Real", probabilities["real"]


def draw_results(image_bgr, faces):
    """Copy of the image with a numbered box on every face: green = Real, red = AI-Manipulated."""
    picture = image_bgr.copy()
    thickness = max(2, round(max(picture.shape[:2]) / 400))     # thicker lines on big photos
    for number, face in enumerate(faces, 1):
        x, y, w, h = face["box"][:4]
        colour = (0, 200, 0) if face["label"] == "Real" else (0, 0, 230)   # BGR
        cv2.rectangle(picture, (x, y), (x + w, y + h), colour, thickness)
        cv2.putText(picture, f"Face {number}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    thickness / 3, colour, thickness)
    return picture


def analyse_image(image_bgr, face_detector, classifier):
    """Find every face, classify each one. Returns a dictionary the app and the CLI can show."""
    boxes = sorted(detect_faces(face_detector, image_bgr), key=lambda box: box[0])   # left to right
    crops = [model_crop(image_bgr, box) for box in boxes]
    faces = []
    for box, crop, probabilities in zip(boxes, crops, classifier.predict(crops)):
        label, confidence = verdict(probabilities)
        faces.append({"box": box, "crop": crop, "real": probabilities["real"],
                      "fake": probabilities["fake"], "label": label, "confidence": confidence})
    return {"faces": faces, "boxed": draw_results(image_bgr, faces)}


def main():
    parser = argparse.ArgumentParser(description="Real or fake? Check every face in some images.")
    parser.add_argument("images", nargs="+", help="image files")
    parser.add_argument("--save", help="folder for the face crops and the image with boxes")
    args = parser.parse_args()

    classifier = DeepfakeClassifier()
    print(f"Model: {MODEL_ID} on {classifier.device}\n")
    with load_detector() as face_detector:
        for path in args.images:
            try:
                image = read_image(path)
            except ValueError as error:
                print(f"{path}: {error}\n")
                continue
            result = analyse_image(image, face_detector, classifier)
            if not result["faces"]:
                print(f"{path}: no face found\n")
                continue
            print(f"{path}: {len(result['faces'])} face(s)")
            for i, face in enumerate(result["faces"], 1):
                print(f"  face {i}: {face['label']:<14}  Real {face['real']:6.1%}   Fake {face['fake']:6.1%}")
            print()
            if args.save:
                out = Path(args.save)
                out.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out / f"{Path(path).stem}_boxes.jpg"), result["boxed"])
                for i, face in enumerate(result["faces"], 1):
                    cv2.imwrite(str(out / f"{Path(path).stem}_face{i}.png"),
                                cv2.cvtColor(face["crop"], cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
