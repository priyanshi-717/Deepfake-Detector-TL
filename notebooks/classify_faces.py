import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classifier import DeepfakeClassifier, DEFAULT_MODEL

# usage: python3 notebooks/classify_faces.py [folder] [model_name]
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "faces"
model = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL
clf = DeepfakeClassifier(model)

n_fake = n_total = 0
for path in sorted(folder.glob("*.jpg")):
    result = clf.predict(cv2.imread(str(path)))
    n_total += 1
    n_fake += result["label"] == "Fake"
    print(f"{path.name}: {result['label']}  (fake probability {result['fake_prob']:.3f})")
print(f"\n{n_fake} of {n_total} images predicted Fake  [{model}]")