import random
from pathlib import Path
from PIL import Image

# import classifier
# import classifier_siglip
from classifier_community import load_model
from face_extractor import create_detector
from pipeline import analyze

files = sorted(f for f in Path("data/images1024x1024").rglob("*")
               if f.suffix.lower() in {".png", ".jpg", ".jpeg"})
print(f"Found {len(files)} images")
random.seed(42)   # same sample every run
files = random.sample(files, min(100, len(files)))

detector = create_detector()
model = load_model()

correct = total = 0
for f in files:
    results = analyze(Image.open(f), detector, model)
    if not results:
        print(f"{f.name}: no face")
        continue
    scores = results[0]["scores"]   # first face only
    total += 1
    if scores["Real"] >= 0.5:
        correct += 1
    else:
        print(f"Wrong: {f.name}  Fake={scores['Fake']:.3f}")

print(f"Community: {correct}/{total} real images correct")