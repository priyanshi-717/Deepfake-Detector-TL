"""
Week 2 verification script:
Runs FaceExtractor -> DeepfakeDetector end-to-end on a single image.
"""

import argparse
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import DeepfakeDetector, MODEL_REGISTRY
from src.face_extractor import FaceExtractor


def main() -> None:
    parser = argparse.ArgumentParser(description="Test Week 2 deepfake classifier on an image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--model",
        type=str,
        default="vit-v2",
        choices=list(MODEL_REGISTRY.keys()),
        help="Which pre-trained model to use",
    )
    args = parser.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    extractor = FaceExtractor(min_confidence=0.5)
    try:
        faces = extractor.extract_faces_from_image(rgb)
    finally:
        extractor.close()

    if not faces:
        print(f"No faces detected in {args.image}.")
        return

    print(f"Loading model '{args.model}' (first run downloads ~340 MB into local cache)...")
    t0 = time.time()
    detector = DeepfakeDetector(model_key=args.model)
    print(f"Loaded {detector.model_name} on {detector.device} in {time.time() - t0:.2f}s")
    print(f"Raw model labels: {detector.model.config.id2label}\n")

    for idx, face in enumerate(faces, start=1):
        t1 = time.time()
        pred = detector.predict_face(face["crop"])
        elapsed = time.time() - t1
        print(
            f"Face {idx} (detect conf {face['confidence']*100:.1f}%): "
            f"Prediction = {pred['label']} ({pred['confidence']*100:.2f}%) | "
            f"Real: {pred['real_prob']*100:.2f}%, Fake: {pred['fake_prob']*100:.2f}% "
            f"[{elapsed:.2f}s]"
        )


if __name__ == "__main__":
    main()