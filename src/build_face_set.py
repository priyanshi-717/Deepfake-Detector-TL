"""Week 3: collect a mixed, labelled face set and save what each model sees in it.

Run from the project root (downloads a few hundred MB the first time):
    python src/build_face_set.py

Pictures come from three places, so no single dataset can stand for "real" or "fake":
  openforensics  real photos + swapped faces      (dima806 was trained on this dataset)
  stylegan       real FFHQ photos + StyleGAN faces
  dff            real IMDB-WIKI photos + face swaps, inpainting and text-to-image fakes

Every face gets the same crop, size and JPEG quality. Otherwise a model could cheat by
learning "big sharp file = real" instead of looking at the face.
Output: data/face_set.npz (not uploaded to GitHub).
"""
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfFileSystem, hf_hub_download
from PIL import Image
from transformers import AutoImageProcessor, ViTForImageClassification

from detector import CROP_MARGIN, MODEL_ID
from face_pipeline import crop_face, detect_faces, extract_frames, load_detector

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "face_set.npz"
SECOND_MODEL_ID = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
PER_KIND = 800          # pictures per kind, before face detection
SIZE = 256              # every face is stored at this size
JPEG_QUALITY = 90
QUALITY_NAMES = ["face_size", "sharpness", "brightness", "head_turn", "detector_score"]


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def from_parquet(repo, file, fake_label, source, fake_kind):
    """Yield (image, is_fake, kind, source, person) from a dataset stored as a table."""
    table = pq.read_table(hf_hub_download(repo, file, repo_type="dataset")).to_pandas()
    for is_fake in (0, 1):
        rows = table[(table["label"] == fake_label) == bool(is_fake)].sample(PER_KIND, random_state=0)
        for index, row in rows.iterrows():
            kind = fake_kind if is_fake else f"{source}_real"
            yield decode(row["image"]["bytes"]), is_fake, kind, source, f"{source}_{index}"


def from_dff():
    """The same people in all four folders, read straight from the remote zip files."""
    files = HfFileSystem()
    names = None
    for folder, kind in (("wiki", "dff_real"), ("insight", "face_swap"),
                         ("inpainting", "inpainting"), ("text2img", "text_to_image")):
        path = f"datasets/OpenRL/DeepFakeFace/{folder}.zip"
        with zipfile.ZipFile(files.open(path, block_size=8 * 2**20)) as archive:
            if names is None:
                names = [n.split("/", 1)[1] for n in archive.namelist() if n.endswith(".jpg")][:PER_KIND]
            for name in names:
                yield decode(archive.read(f"{folder}/{name}")), int(kind != "dff_real"), kind, "dff", f"dff_{name}"


def from_video():
    """Real webcam footage of one person. Only ever used for testing."""
    path = ROOT / "data" / "samples" / "head-pose-face-detection-female.mp4"
    for _, frame in extract_frames(path, 1.0):
        yield frame, 0, "webcam_real", "webcam", "webcam"


def head_turn(face_detector, crop):
    """0 = looking at the camera; bigger = turned sideways. Uses BlazeFace's eye and nose points."""
    import mediapipe as mp
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    found = face_detector.detect(image).detections
    if not found:
        return np.nan
    eye_a, eye_b, nose = found[0].keypoints[:3]
    width = abs(eye_b.x - eye_a.x)
    return abs(nose.x - (eye_a.x + eye_b.x) / 2) / max(width, 1e-3)


def prepare(face_detector, image):
    """Largest face -> (same-format crop, quality clues), or None when no face is found."""
    boxes = detect_faces(face_detector, image) if image is not None else []
    if not boxes:
        return None
    box = max(boxes, key=lambda b: b[2] * b[3])
    crop = crop_face(image, box, size=SIZE, margin=CROP_MARGIN)
    crop = decode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1])
    grey = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    quality = [max(box[2], box[3]), cv2.Laplacian(grey, cv2.CV_64F).var(), grey.mean(),
               head_turn(face_detector, crop), box[4]]
    return crop, quality


class FeatureModel:
    """A pre-trained ViT that returns its fake probability and its internal features."""

    def __init__(self, model_id):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = ViTForImageClassification.from_pretrained(model_id).eval().to(self.device)

    def __call__(self, crops_bgr, batch=32):
        scores, features = [], []
        for start in range(0, len(crops_bgr), batch):
            pictures = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops_bgr[start:start + batch]]
            inputs = self.processor(images=pictures, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model.vit(**inputs).last_hidden_state[:, 0]      # the [CLS] token
                logits = self.model.classifier(hidden)
            # one output -> sigmoid; two outputs -> softmax, where index 1 is Fake for dima806
            fake = logits.sigmoid()[:, 0] if logits.shape[1] == 1 else logits.softmax(-1)[:, 1]
            scores.append(fake.cpu().numpy())
            features.append(hidden.cpu().numpy())
        return np.concatenate(scores), np.concatenate(features)


def main():
    sources = [
        from_parquet("Hemg/deepfake-and-real-images", "data/train-00004-of-00005.parquet", 0,
                     "openforensics", "openforensics_fake"),
        from_parquet("TheKernel01/140k-Real-and-Fake-Faces", "data/test-00000-of-00002.parquet", 1,
                     "stylegan", "stylegan_fake"),
        from_dff(),
        from_video(),
    ]
    crops, quality, info, missed = [], [], [], {}
    with load_detector() as face_detector:
        for source in sources:
            for image, is_fake, kind, name, person in source:
                ready = prepare(face_detector, image)
                if ready is None:
                    missed[kind] = missed.get(kind, 0) + 1
                    continue
                crops.append(ready[0])
                quality.append(ready[1])
                info.append((is_fake, kind, name, person))
            print(f"{len(crops)} faces so far", flush=True)
    print("No face found:", missed)

    first_score, first_features = FeatureModel(MODEL_ID)(crops)
    second_score, second_features = FeatureModel(SECOND_MODEL_ID)(crops)
    fake, kind, source, person = (np.array(column) for column in zip(*info))
    np.savez_compressed(
        OUTPUT, crops=np.array(crops), quality=np.array(quality, dtype=np.float32),
        fake=fake.astype(int), kind=kind, source=source, person=person,
        first_score=first_score, first_features=first_features,
        second_score=second_score, second_features=second_features)
    print("Saved", OUTPUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
