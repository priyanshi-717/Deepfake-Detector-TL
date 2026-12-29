import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from faces import FaceCropper
from classifier import DeepfakeClassifier

# usage: python3 notebooks/errors_at_margin.py [margin] [model_name]
margin = float(sys.argv[1]) if len(sys.argv) > 1 else 1.5
model = sys.argv[2] if len(sys.argv) > 2 else "dima806/deepfake_vs_real_image_detection"

SETS = {"test/real": "Real", "test/fake": "Fake", "photos": "Real"}
cropper = FaceCropper(margin=margin)
clf = DeepfakeClassifier(model)

for folder, truth in SETS.items():
    d = ROOT / "data" / folder
    paths = sorted(list(d.glob("*.jpg")) + list(d.glob("*.jpeg")) + list(d.glob("*.png")))
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        crops = cropper.crop(img)
        note = "" if crops else " (no face found, whole image used)"
        for i, c in enumerate(crops or [img]):
            r = clf.predict(c)
            if r["label"] != truth:
                print(f"RESULT WRONG {folder}/{p.name} face{i}: true {truth}, "
                      f"predicted {r['label']} (fake probability {r['fake_prob']:.3f}){note}")
print("RESULT done")