import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from frames import extract_frames
from faces import FaceCropper
from classifier import DeepfakeClassifier, DEFAULT_MODEL

video = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "data" / "sample.mp4")
model = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_MODEL

frames = extract_frames(video)
clf = DeepfakeClassifier(model)

for margin in [0.0, 0.1, 0.2, 0.4]:
    cropper = FaceCropper(margin=margin)
    scores = [clf.predict(face)["fake_prob"] for f in frames for face in cropper.crop(f)]
    n_fake = sum(s >= 0.5 for s in scores)
    print(f"RESULT margin={margin}: {n_fake}/{len(scores)} predicted Fake, "
          f"mean fake probability {sum(scores) / len(scores):.3f}")