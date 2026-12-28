"""Week 2 pipeline: image -> face detection -> face crop -> deepfake classifier -> scores."""
import os
import urllib.request

import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
from transformers import AutoImageProcessor, AutoModelForImageClassification

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_MODEL_PATH = "blaze_face_short_range.tflite"
CLASSIFIER_ID = "dima806/deepfake_vs_real_image_detection"  # change after mentor approval
MARGIN = 0.2  # extra space around the detected face box

# BlazeFace shrinks its input to about 128x128 pixels, so small faces in a big photo
# become a few pixels wide and are missed. To fix that we also search inside smaller
# overlapping square tiles, where the same faces look bigger.
TILE_SCALES = (1.0, 0.5, 0.25)  # tile side as a fraction of the shorter image side
MIN_TILE = 256                  # never use tiles smaller than this many pixels

# Searching many tiles also finds more false "faces" (hands, objects), so we filter:
MIN_FACE_SCORE = 0.75  # ignore detections the face detector is less sure about
MIN_FACE_PX = 40       # ignore faces narrower than this (too small to classify reliably)


def load_face_detector(min_confidence=0.5):
    """Download the BlazeFace model once, then create a MediaPipe face detector."""
    if not os.path.exists(FACE_MODEL_PATH):
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
    options = vision.FaceDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=FACE_MODEL_PATH),
        min_detection_confidence=min_confidence,
    )
    return vision.FaceDetector.create_from_options(options)


def load_classifier(model_id=CLASSIFIER_ID):
    """Load the pre-trained Hugging Face image classifier and its preprocessor."""
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForImageClassification.from_pretrained(model_id)
    model.eval()  # inference mode: no training behaviour such as dropout
    return processor, model


def _tile_origins(length, tile, stride):
    """Start positions of tiles along one axis; the last tile touches the image edge."""
    if tile >= length:
        return [0]
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _overlap(a, b):
    """Intersection area divided by the smaller box's area (1.0 = one box inside the other)."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (iw * ih) / smaller


def _merge_duplicates(found, max_overlap=0.6):
    """Keep the highest-scoring box when several boxes cover the same face."""
    kept = []
    for d in sorted(found, key=lambda d: d["score"], reverse=True):
        if all(_overlap(d["box"], k["box"]) < max_overlap for k in kept):
            kept.append(d)
    return kept


def find_face_boxes(detector, rgb, min_score=MIN_FACE_SCORE):
    """Search the whole image and overlapping tiles. Returns boxes in full-image pixels."""
    h, w, _ = rgb.shape
    short = min(h, w)
    tile_sizes = sorted({min(max(int(short * s), MIN_TILE), short) for s in TILE_SCALES}, reverse=True)
    found = []
    for tile in tile_sizes:
        tol = max(2, int(0.02 * tile))  # boxes this close to a tile edge are probably cut-off faces
        for y0 in _tile_origins(h, tile, tile // 2):
            for x0 in _tile_origins(w, tile, tile // 2):
                crop = np.ascontiguousarray(rgb[y0:y0 + tile, x0:x0 + tile])
                result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
                for det in result.detections:
                    score = det.categories[0].score
                    if score < min_score:  # not sure enough that this is a face
                        continue
                    b = det.bounding_box
                    lx1, ly1 = b.origin_x, b.origin_y
                    lx2, ly2 = lx1 + b.width, ly1 + b.height
                    # skip faces cut by an inner tile edge (a complete copy lies in another tile)
                    if (x0 > 0 and lx1 <= tol) or (y0 > 0 and ly1 <= tol):
                        continue
                    if (x0 + tile < w and lx2 >= tile - tol) or (y0 + tile < h and ly2 >= tile - tol):
                        continue
                    found.append({"box": (x0 + lx1, y0 + ly1, x0 + lx2, y0 + ly2), "score": score})
    return _merge_duplicates(found)


def detect_faces(detector, pil_image, min_score=MIN_FACE_SCORE, min_face_px=MIN_FACE_PX):
    """Return a list of {"box", "crop", "det_score"} for every face found."""
    rgb = np.array(pil_image.convert("RGB"))
    h, w, _ = rgb.shape
    faces = []
    for d in sorted(find_face_boxes(detector, rgb, min_score), key=lambda d: d["box"][0]):  # left to right
        bx1, by1, bx2, by2 = d["box"]
        if (bx2 - bx1) < min_face_px or (by2 - by1) < min_face_px:  # too small to classify
            continue
        mx, my = int((bx2 - bx1) * MARGIN), int((by2 - by1) * MARGIN)
        x1, y1 = max(0, bx1 - mx), max(0, by1 - my)
        x2, y2 = min(w, bx2 + mx), min(h, by2 + my)
        if x2 <= x1 or y2 <= y1:  # skip empty boxes
            continue
        faces.append({
            "box": (x1, y1, x2, y2),
            "crop": Image.fromarray(rgb[y1:y2, x1:x2]),
            "det_score": d["score"],
        })
    return faces


def classify_face(processor, model, face_img):
    """Return {"Real": p, "Fake": p} for one face crop."""
    inputs = processor(images=face_img, return_tensors="pt")  # resize + normalise
    with torch.no_grad():
        logits = model(**inputs).logits                       # raw scores
    probs = torch.softmax(logits, dim=-1)[0]                  # scores -> probabilities
    scores = {}
    for idx, p in enumerate(probs.tolist()):
        label = model.config.id2label[idx]                    # "Real"/"Fake" or "Realism"/"Deepfake"
        scores["Real" if label.lower().startswith("real") else "Fake"] = p
    return scores


def analyze_image(pil_image, detector, processor, model,
                  min_score=MIN_FACE_SCORE, min_face_px=MIN_FACE_PX):
    """Full pipeline. Returns (image, results); results is empty if no face is found."""
    pil_image = ImageOps.exif_transpose(pil_image).convert("RGB")  # fix phone-photo rotation
    results = []
    for face in detect_faces(detector, pil_image, min_score, min_face_px):
        scores = classify_face(processor, model, face["crop"])
        results.append({**face, "scores": scores, "prediction": max(scores, key=scores.get)})
    return pil_image, results
