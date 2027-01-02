"""Week 2: image -> faces -> pre-trained deepfake classifier -> Real/Fake scores.

Run from the project root:
    python src/detector.py photo.jpg
    python src/detector.py photo1.jpg photo2.png --save outputs/week2

Every step is explained in notebooks/week2_classifier.ipynb.
Before importing this file, put src/ on the Python path (app.py does this).
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from huggingface_hub import snapshot_download
from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTForImageClassification

from face_pipeline import crop_face, detect_faces, load_detector

MODEL_ID = "dima806/deepfake_vs_real_image_detection"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
# Week 3: our own fine-tuned model, made by src/finetune.py. Downloaded from Hugging Face when the folder is missing.
FINETUNED_ID = "PIYOOSH29/deepfake-face-detector"
FINETUNED_DIR = Path(__file__).resolve().parent.parent / "models" / "final"
# A second model, trained further on video frames by src/finetune_video.py. Used for videos only.
VIDEO_ID = "PIYOOSH29/deepfake-video-detector"
VIDEO_DIR = FINETUNED_DIR.parent / "video"

# The model was trained on 256 x 256 face pictures where the picture is about
# 2.4 times as wide as the face box. Margin 1.4 makes our crops look the same
# (box x 2.4). Week 1's margin of 0.5 zoomed in too far, and the model then
# called almost every real face fake (see the notebook, Part D).
CROP_MARGIN = 1.4
MAX_SIDE = 1600          # bigger photos are shrunk first: faster, same faces
THRESHOLD = 0.5          # call a face fake when P(fake) is at least this
MIN_FACE = 64            # smaller face boxes (pixels) are "Not sure": validation accuracy drops from 89% to 84% at 48
# Average and spread of each colour channel, as in the fine-tuned model's training pictures
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


# ---------- 1. Reading an image safely ----------

def shrink(image):
    """Make very big pictures at most MAX_SIDE pixels wide or tall."""
    scale = MAX_SIDE / max(image.shape[:2])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image


def read_image(data):
    """Turn uploaded bytes (or a file path) into a BGR image. ValueError if it is not an image."""
    try:
        picture = Image.open(data)
        picture = ImageOps.exif_transpose(picture)      # phone photos store their rotation separately
        picture = picture.convert("RGB")                # PNG transparency, greyscale, CMYK -> RGB
    except Exception as error:
        raise ValueError(f"This file is not an image that can be opened ({error}).") from error

    return shrink(cv2.cvtColor(np.array(picture), cv2.COLOR_RGB2BGR))


# ---------- 2. Cropping a face the way the model expects ----------

def model_crop(image_bgr, box, size=224, margin=CROP_MARGIN):
    """Week 1's square crop, with the margin the model was trained on. Returns RGB."""
    return cv2.cvtColor(crop_face(image_bgr, box, size=size, margin=margin), cv2.COLOR_BGR2RGB)


# ---------- 3. The pre-trained classifier ----------

class DeepfakeClassifier:
    """A Hugging Face image classifier that answers Real or Fake for face pictures."""

    name, crop_size, margin = "dima806 (pre-trained)", 224, CROP_MARGIN
    not_sure = (THRESHOLD, THRESHOLD)       # no "Not sure" band: we did not tune one for this model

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


class FineTunedClassifier:
    """Week 3: the CommunityForensics ViT after our own training. One output: P(fake)."""

    name, crop_size, margin = "Fine-tuned CommunityForensics ViT", 256, CROP_MARGIN
    not_sure = (0.19, 0.81)                 # chosen on validation faces by src/compare_models.py

    def __init__(self, source=FINETUNED_DIR, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ViTForImageClassification.from_pretrained(source).eval().to(self.device)

    @staticmethod
    def _prepare(face_rgb):
        """Same size and JPEG step as every training picture."""
        bgr = cv2.cvtColor(face_rgb, cv2.COLOR_RGB2BGR)
        if bgr.shape[:2] != (256, 256):
            bgr = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)
        saved = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
        return cv2.cvtColor(cv2.imdecode(saved, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def predict(self, faces_rgb):
        if not faces_rgb:
            return []
        batch = torch.from_numpy(np.stack([self._prepare(f) for f in faces_rgb]))
        batch = (batch.permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
        with torch.inference_mode():
            logits = self.model(batch.to(self.device), interpolate_pos_encoding=True).logits[:, 0]
        return [{"real": 1 - p, "fake": p} for p in logits.sigmoid().cpu().tolist()]


class VideoClassifier(FineTunedClassifier):
    """The same network after more training, on video frames with a tighter crop."""

    name = "Fine-tuned video model"

    def __init__(self, folder=VIDEO_DIR, device=None):
        super().__init__(folder, device)
        settings = json.loads((Path(folder) / "video.json").read_text())
        self.crop_size, self.margin = settings["size"], settings["margin"]
        self.not_sure = tuple(settings.get("not_sure", (THRESHOLD, THRESHOLD)))

    @staticmethod
    def _prepare(face_rgb):
        return face_rgb                     # already the right size; no extra JPEG step in training


def load_video_classifier(photo_classifier):
    """Our video model, from this computer or Hugging Face. If neither works, the photo model."""
    if (VIDEO_DIR / "video.json").exists():
        return VideoClassifier()
    try:
        return VideoClassifier(snapshot_download(VIDEO_ID))
    except OSError as error:
        print(f"WARNING: could not download {VIDEO_ID}, using the weaker photo model for videos.\n{error}")
        return photo_classifier


def load_classifier():
    """Our fine-tuned model, from this computer or Hugging Face. If neither works, the Week 2 model."""
    if (FINETUNED_DIR / "config.json").exists():
        return FineTunedClassifier()
    try:
        return FineTunedClassifier(FINETUNED_ID)
    except OSError as error:
        print(f"WARNING: could not download {FINETUNED_ID}, using the weaker Week 2 model.\n{error}")
        return DeepfakeClassifier()


# ---------- 4. Everything together ----------

def verdict(probabilities, box, not_sure=(THRESHOLD, THRESHOLD)):
    """Label, confidence and, for "Not sure", the reason."""
    low, high = not_sure
    confidence = max(probabilities["real"], probabilities["fake"])
    if max(box[2], box[3]) < MIN_FACE:
        return "Not sure", confidence, "The face is too small to judge."
    if low <= probabilities["fake"] < high:
        return "Not sure", confidence, "The score is too close to call."
    return ("AI-Manipulated" if probabilities["fake"] >= high else "Real"), confidence, ""


def draw_results(image_bgr, faces):
    """Copy of the image with numbered boxes: green = Real, red = AI-Manipulated, orange = Not sure."""
    colours = {"Real": (0, 200, 0), "AI-Manipulated": (0, 0, 230), "Not sure": (0, 140, 255)}   # BGR
    picture = image_bgr.copy()
    thickness = max(2, round(max(picture.shape[:2]) / 400))     # thicker lines on big photos
    for number, face in enumerate(faces, 1):
        x, y, w, h = face["box"][:4]
        colour = colours[face["label"]]
        cv2.rectangle(picture, (x, y), (x + w, y + h), colour, thickness)
        cv2.putText(picture, f"Face {number}", (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    thickness / 3, colour, thickness)
    return picture


def analyse_image(image_bgr, face_detector, classifier):
    """Find every face, classify each one. Returns a dictionary the app and the CLI can show."""
    boxes = sorted(detect_faces(face_detector, image_bgr), key=lambda box: box[0])   # left to right
    crops = [model_crop(image_bgr, box, classifier.crop_size, classifier.margin) for box in boxes]
    faces = []
    for box, crop, probabilities in zip(boxes, crops, classifier.predict(crops)):
        label, confidence, reason = verdict(probabilities, box, classifier.not_sure)
        faces.append({"box": box, "crop": crop, "real": probabilities["real"],
                      "fake": probabilities["fake"], "label": label, "confidence": confidence, "reason": reason,
                      "too_small": max(box[2], box[3]) < MIN_FACE})
    return {"faces": faces, "boxed": draw_results(image_bgr, faces)}


def main():
    parser = argparse.ArgumentParser(description="Real or fake? Check every face in some images.")
    parser.add_argument("images", nargs="+", help="image files")
    parser.add_argument("--save", help="folder for the face crops and the image with boxes")
    args = parser.parse_args()

    classifier = load_classifier()
    print(f"Model: {classifier.name} on {classifier.device}\n")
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
                print(f"  face {i}: {face['label']:<14}  Real {face['real']:6.1%}   Fake {face['fake']:6.1%}   {face['reason']}")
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
