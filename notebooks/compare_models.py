import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classifier import DeepfakeClassifier

MODELS = [
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-Model",
]
# folder (under data/) -> what the images really are
SETS = {
    "test/real": "Real",
    "test/fake": "Fake",
    "test/real_world": "Real",
    "faces": "Real",          # crops from the stock video (real people)
}

for model in MODELS:
    clf = DeepfakeClassifier(model)
    print(f"\nRESULT model: {model}")
    for folder, truth in SETS.items():
        paths = sorted((ROOT / "data" / folder).glob("*.jpg"))
        correct = 0
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            correct += clf.predict(img)["label"] == truth
        print(f"RESULT   {folder:<16} (true: {truth}) {correct}/{len(paths)} correct")