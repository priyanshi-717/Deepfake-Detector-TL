"""Print Real/Fake scores for every face in an image.

Run: python -m src.predict path/to/image.jpg
"""
import argparse

import cv2

from src.pipeline import analyze_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    path = parser.parse_args().image
    image = cv2.imread(path)
    if image is None:
        raise SystemExit(f"Could not read an image from {path}")
    results = analyze_image(image)
    if not results:
        raise SystemExit("No face found.")
    for i, r in enumerate(results, 1):
        print(f"Face {i}: {r['verdict']}  Real={r['Real']:.3f}  Fake={r['Fake']:.3f}")


if __name__ == "__main__":
    main()
