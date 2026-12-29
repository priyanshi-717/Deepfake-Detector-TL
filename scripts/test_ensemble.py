"""CLI integration check and dependency-light unit checks for Week 3B."""
from __future__ import annotations

import argparse
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PIL import Image, ImageOps
from src.detector import ModelPool, run_calibrated_ensemble, display_fake_prob, _raw_fake_index
from src.detector_config import ensemble_fake_prob, ensemble_verdict


class EnsembleChecks(unittest.TestCase):
    def test_polarity_and_sequential_loading(self):
        live = set()
        crops = []
        scores = {"tamarillo-small": .10, "siglip2": .90, "vit-v2": .20}
        class FakeModel:
            def __init__(self, model_key, device):
                self.key = model_key
                if live:
                    raise AssertionError("Loaded new weights before releasing old weights")
                live.add(model_key)
            def predict_face(self, face, apply_inversion=True):
                crops.append((self.key, face.size, apply_inversion))
                raw = scores[self.key]
                p = display_fake_prob(self.key, raw) if apply_inversion else raw
                return {"fake_prob": p, "inversion_applied": self.key == "vit-v2" and apply_inversion}
            def close(self):
                live.remove(self.key)

        class Extractor:
            def extract_faces(self, image, padding):
                size = 140 if padding == .40 else 110
                primary = {"crop": Image.new("RGB", (size, size)), "confidence": .9,
                           "bbox": (20, 20, 120, 120)}
                other = {"crop": Image.new("RGB", (size, size)), "confidence": .95 if padding == .40 else .8,
                         "bbox": (180, 180, 240, 240)}
                return [other, primary]

        pool = ModelPool(factory=FakeModel)
        try:
            proxy = pool.loader("vit-v2")
            self.assertIs(proxy, pool.loader("vit-v2"))
            self.assertAlmostEqual(proxy.predict_face(Image.new("RGB", (1, 1)))["fake_prob"], .8)
            crops.clear()
            result = run_calibrated_ensemble(Image.new("RGB", (250, 250)), Extractor(),
                                            detector_loader=pool.loader)
            self.assertEqual(crops, [("tamarillo-small", (140, 140), False),
                                    ("siglip2", (110, 110), False), ("vit-v2", (110, 110), False)])
            self.assertEqual(result["raw_probs"], scores)
            self.assertAlmostEqual(result["per_model"]["vit-v2"]["fake_prob"], .8)
            self.assertAlmostEqual(result["calibrated_fake_prob"], ensemble_fake_prob(scores))
            wrongly_flipped = {**scores, "vit-v2": .8}
            self.assertNotAlmostEqual(result["calibrated_fake_prob"], ensemble_fake_prob(wrongly_flipped))
            self.assertEqual(result["verdict"], ensemble_verdict(result["fake_prob"]))
            self.assertIsNotNone(result["disagreement_warning"])
            self.assertEqual(live, {"vit-v2"})
        finally:
            pool.release()
        self.assertFalse(live)

    def test_raw_index(self):
        self.assertEqual(_raw_fake_index("vit-v2", {0: "Realism", 1: "Deepfake"}), 1)
        with self.assertRaises(ValueError):
            _raw_fake_index("vit-v2", {0: "Fake", 1: "Real"})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--min-confidence", type=float, default=.5)
    parser.add_argument("--self-test", action="store_true", help="Run mock tests without downloads.")
    args = parser.parse_args()
    if args.self_test:
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(EnsembleChecks))
        if not result.wasSuccessful():
            return 1
        if args.image is None:
            return 0
    if args.image is None or not args.image.is_file():
        parser.error("--image must be an existing file (unless using --self-test)")
    if not 0 <= args.min_confidence <= 1:
        parser.error("--min-confidence must be between 0 and 1")
    from src.face_extractor import FaceExtractor
    with Image.open(args.image) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    result = run_calibrated_ensemble(image, FaceExtractor(min_confidence=args.min_confidence),
                                    args.min_confidence, low_ram=True)
    for key, row in result["per_model"].items():
        print(f"{key:16} padding={row['padding']:.2f} raw fake={row['raw_fake_prob']:.4%} displayed fake={row['fake_prob']:.4%}")
    raw = result["raw_probs"]
    # Verify independent input/output invariants; do not flip the score fed to calibration.
    assert math.isclose(result["per_model"]["vit-v2"]["fake_prob"], 1 - raw["vit-v2"])
    assert math.isclose(result["calibrated_fake_prob"], ensemble_fake_prob(raw), abs_tol=1e-12)
    print("PASS: ViT-v2 inversion applied exactly once on each path.")
    print(f"Calibrated Fake: {result['fake_prob']:.4%} | Real: {result['real_prob']:.4%}")
    print(f"Verdict: {result['verdict']}")
    if result["disagreement_warning"]:
        print(f"Warning: {result['disagreement_warning']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
