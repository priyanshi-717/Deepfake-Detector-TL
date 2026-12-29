import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from frames import extract_frames
from faces import FaceCropper
from classifier import DeepfakeClassifier

# usage: python3 notebooks/margin_sweep.py [model_name ...]
MODELS = sys.argv[1:] or [
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-Model",
]
MARGINS = [0.8, 1.0, 1.25, 1.5, 2.0]


def load_folder(name):
    d = ROOT / "data" / name
    paths = sorted(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png")))
    return [cv2.imread(str(p)) for p in paths]


# name -> (full, uncropped images, true label)
SETS = {
    "test/real": (load_folder("test/real"), "Real"),
    "test/fake": (load_folder("test/fake"), "Fake"),
    "photos": (load_folder("photos"), "Real"),
    "video": (extract_frames(str(ROOT / "data" / "sample.mp4")), "Real"),
}

cropper = FaceCropper()
for model in MODELS:
    clf = DeepfakeClassifier(model)
    print(f"\nRESULT model: {model}")
    for m in MARGINS:
        cropper.margin = m
        parts = []
        for name, (images, truth) in SETS.items():
            correct = total = 0
            for img in images:
                if img is None:
                    continue
                crops = cropper.crop(img) or [img]     # no face found: use the whole image
                for c in crops:
                    total += 1
                    correct += clf.predict(c)["label"] == truth
            parts.append(f"{name} {correct}/{total}")
        print(f"RESULT   margin={m}: " + " | ".join(parts))