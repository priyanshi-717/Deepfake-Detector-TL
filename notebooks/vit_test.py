from pathlib import Path
from transformers import pipeline

ROOT = Path(__file__).resolve().parent.parent

clf = pipeline("image-classification", model="google/vit-base-patch16-224")
for r in clf(str(ROOT / "data" / "sample.jpg")):
    print(f"{r['label']}: {r['score']:.3f}")