import sys
import cv2
import numpy as np
from PIL import Image, ImageOps

from face_extractor import create_detector, detect_faces, crop_face
from classifier_community import load_model, predict   # or: from classifier import ...

def analyze(image, detector, model):
    """PIL image -> list of results, one per face (empty list if no face)."""
    # apply the phone's rotation info and force 3 colour channels
    image = ImageOps.exif_transpose(image).convert("RGB")
    rgb = np.array(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)   # your detector expects BGR

    results = []
    for (x, y, w, h, _) in detect_faces(detector, bgr):
        crop = crop_face(rgb, x, y, w, h)          # crop the RGB version
        if crop.size == 0:
            continue
        face = Image.fromarray(crop)
        results.append({"face": face, "scores": predict(face, model)})
    return results

if __name__ == "__main__":
    detector = create_detector()
    model = load_model()
    results = analyze(Image.open(sys.argv[1]), detector, model)

    if not results:
        print("No face detected.")
    for i, r in enumerate(results, start=1):
        r["face"].save(f"outputs/face_{i}.png")
        print(f"Face {i}: {r['scores']}")