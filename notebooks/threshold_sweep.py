import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classifier import DeepfakeClassifier

model = sys.argv[1] if len(sys.argv) > 1 else "prithivMLmods/Deep-Fake-Detector-Model"
clf = DeepfakeClassifier(model)


def fake_probs(folder):
    probs = []
    for p in sorted((ROOT / "data" / folder).glob("*.jpg")):
        img = cv2.imread(str(p))
        if img is not None:
            probs.append(clf.predict(img)["fake_prob"])
    return probs


fake = fake_probs("test/fake")
real = fake_probs("test/real")
real_world = fake_probs("test/real_world")

print(f"RESULT model: {model}")
print("RESULT threshold | fakes caught | clean reals wrongly flagged | real-world reals wrongly flagged")
for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    caught = sum(p >= t for p in fake)
    fp_clean = sum(p >= t for p in real)
    fp_rw = sum(p >= t for p in real_world)
    print(f"RESULT   {t:<5}    | {caught:>2}/{len(fake)}        | "
          f"{fp_clean:>2}/{len(real)}                       | {fp_rw:>2}/{len(real_world)}")