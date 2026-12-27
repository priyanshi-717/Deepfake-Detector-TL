"""Image deepfake detection pipeline.

Input Image -> Face Detection -> Face Cropping -> Preprocessing
            -> Deepfake Classification -> Prediction & Confidence Scores

CLI usage:
    python src/pipeline.py data/public_sample.jpg
    python src/pipeline.py test_images/photo.jpg prithivMLmods/Deep-Fake-Detector-v2-Model
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classifier import DEFAULT_MODEL, DeepfakeClassifier  # noqa: E402
from face_detection import detect_faces  # noqa: E402


def analyze_image(pil_image, classifier):
    """Run the full pipeline on a PIL image.

    Returns {"faces": [...], "verdict": str or None}. Each face has box, detection score,
    crop (PIL image) and result (Real/Fake probabilities). verdict is None if no face is found.
    """
    image = ImageOps.exif_transpose(pil_image).convert("RGB")  # fix phone-photo rotation
    faces = detect_faces(np.array(image))

    results = []
    for f in faces:
        crop = Image.fromarray(f["crop"])
        results.append({
            "box": f["box"],
            "detection_score": f["score"],
            "crop": crop,
            "result": classifier.predict(crop),
        })

    if not results:
        return {"faces": [], "verdict": None}  # no face detected

    # Multiple faces: flag the image if any face is more likely fake than real
    verdict = "AI-Manipulated" if any(r["result"]["fake"] > 0.5 for r in results) else "Real"
    return {"faces": results, "verdict": verdict}


def draw_boxes(pil_image, analysis):
    """Return an RGB array with a box and label on every face (green = Real, red = Fake)."""
    img = np.array(ImageOps.exif_transpose(pil_image).convert("RGB"))
    for i, f in enumerate(analysis["faces"], start=1):
        x1, y1, x2, y2 = f["box"]
        res = f["result"]
        color = (220, 40, 40) if res["label"] == "Fake" else (40, 180, 40)
        thickness = max(2, img.shape[1] // 300)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        text = f"#{i} {res['label']} {max(res['real'], res['fake']) * 100:.0f}%"
        cv2.putText(img, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.6, img.shape[1] / 1200), color, thickness)
    return img


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/public_sample.jpg"
    model_id = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

    print("Loading model:", model_id)
    clf = DeepfakeClassifier(model_id)
    print("Model labels:", clf.id2label)

    img = Image.open(path)
    analysis = analyze_image(img, clf)

    if analysis["verdict"] is None:
        print("No face detected - nothing to classify.")
        sys.exit(0)

    print(f"\nFaces found: {len(analysis['faces'])}")
    for i, f in enumerate(analysis["faces"], start=1):
        r = f["result"]
        print(f"Face #{i}: Real={r['real'] * 100:.2f}%  Fake={r['fake'] * 100:.2f}%  "
              f"(logits: {r['logits']}) -> {r['label']}")
    print("Overall verdict:", analysis["verdict"])

    os.makedirs("outputs/week2", exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    out = f"outputs/week2/{name}_prediction.jpg"
    cv2.imwrite(out, cv2.cvtColor(draw_boxes(img, analysis), cv2.COLOR_RGB2BGR))
    print("Saved annotated image to", out)
