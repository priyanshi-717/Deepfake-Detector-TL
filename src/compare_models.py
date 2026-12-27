"""Run every test image through both models and save a Markdown comparison table.

Usage: python src/compare_models.py
Reads:  test_images/*  and  data/public_sample.jpg
Writes: outputs/week2/comparison.md
"""
import glob
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classifier import DeepfakeClassifier  # noqa: E402
from pipeline import analyze_image  # noqa: E402

MODELS = [
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
]

paths = sorted(p for p in glob.glob("test_images/*")
               if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
if os.path.exists("data/public_sample.jpg"):
    paths.insert(0, "data/public_sample.jpg")

rows = ["| Image | Model | Face | Real % | Fake % | Prediction |",
        "|---|---|---|---|---|---|"]

for model_id in MODELS:
    clf = DeepfakeClassifier(model_id)
    short = model_id.split("/")[-1]
    for path in paths:
        name = os.path.basename(path)
        try:
            analysis = analyze_image(Image.open(path), clf)
        except Exception as e:  # invalid or unreadable file
            rows.append(f"| {name} | {short} | - | - | - | invalid file ({type(e).__name__}) |")
            continue
        if analysis["verdict"] is None:
            rows.append(f"| {name} | {short} | - | - | - | no face detected |")
            continue
        for i, f in enumerate(analysis["faces"], start=1):
            r = f["result"]
            rows.append(f"| {name} | {short} | #{i} | {r['real'] * 100:.1f} | "
                        f"{r['fake'] * 100:.1f} | {r['label']} |")

table = "\n".join(rows)
os.makedirs("outputs/week2", exist_ok=True)
open("outputs/week2/comparison.md", "w").write(table + "\n")
print(table)
print("\nSaved to outputs/week2/comparison.md")
