"""Week 3: compare fine-tuned models on the test faces, at normal size and as small faces.

Run from the project root:
    python src/compare_models.py full final

It also picks the "Not sure" limits. They come from the validation faces only: the narrowest
band around 0.5 that leaves at most 5% mistakes among the faces that do get an answer.
The corridor video (real people far from the camera) is never used in training.
"""
import json
import sys

import numpy as np
import torch
from transformers import ViTForImageClassification

from build_face_set import decode
from detector import model_crop
from face_pipeline import detect_faces, extract_frames, load_detector
from finetune import ROOT, load_faces, predict, shrink, summarise

import cv2


def corridor_faces():
    crops = []
    with load_detector() as face_detector:
        for _, frame in extract_frames(ROOT / "data/samples/face-demographics-walking.mp4", 0.5):
            for box in detect_faces(face_detector, frame):
                crop = cv2.cvtColor(model_crop(frame, box, 256), cv2.COLOR_RGB2BGR)
                crops.append(decode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]))
    return crops


def small_copy(faces):
    return {k: [shrink(f, 80, 75) for f in v] for k, v in faces.items()}


def not_sure_band(scores, is_fake):
    """Same distance on both sides of 0.5."""
    p = np.concatenate(list(scores.values()))
    truth = np.concatenate([np.full(len(v), is_fake[k]) for k, v in scores.items()])
    for half in np.arange(0, 0.45, 0.01):
        sure = np.abs(p - 0.5) >= half
        if np.mean((p[sure] >= 0.5) != truth[sure]) <= 0.05:
            break
    return round(0.5 - half, 2), round(0.5 + half, 2)


def with_band(scores, is_fake, low, high):
    p = np.concatenate(list(scores.values()))
    truth = np.concatenate([np.full(len(v), is_fake[k]) for k, v in scores.items()])
    sure = (p < low) | (p >= high)
    return {"answered": float(sure.mean()), "right_when_answered": float(np.mean((p[sure] >= 0.5) == truth[sure]))}


def main():
    splits, is_fake = load_faces()
    del splits["train"]
    corridor = corridor_faces()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets = {"val": splits["val"], "val_small": small_copy(splits["val"]),
            "test": splits["test"], "test_small": small_copy(splits["test"])}
    report = {}
    for name in sys.argv[1:]:
        model = ViTForImageClassification.from_pretrained(ROOT / "models" / name).eval().to(device)
        scores = {s: {k: predict(model, v, device) for k, v in kinds.items()} for s, kinds in sets.items()}
        # normal and small validation faces together decide the band
        both = {k: np.concatenate([scores["val"][k], scores["val_small"][k]]) for k in scores["val"]}
        low, high = not_sure_band(both, is_fake)
        far = predict(model, corridor, device)
        report[name] = {
            "test": summarise(scores["test"], is_fake), "test_small": summarise(scores["test_small"], is_fake),
            "band": [low, high], "test_with_band": with_band(scores["test"], is_fake, low, high),
            "test_small_with_band": with_band(scores["test_small"], is_fake, low, high),
            "corridor": {"faces": len(far), "real": int((far < 0.5).sum()), "sure_real": int((far < low).sum()),
                         "not_sure": int(((far >= low) & (far < high)).sum()), "sure_fake": int((far >= high).sum())}}
    (ROOT / "results" / "week3_comparison.json").write_text(json.dumps(report, indent=2))
    for name, r in report.items():
        print("==", name, "| band", r["band"], "| corridor", r["corridor"])
        for part in ("test", "test_small"):
            t = r[part]
            print(f"  {part:11s} balanced {t['balanced']:.1%} real {t['real']:.1%} fake {t['fake']:.1%} AUC {t['auc']:.3f}",
                  {k: round(v, 2) for k, v in t["kinds"].items()})
            print("              with band:", {k: round(v, 3) for k, v in r[part + "_with_band"].items()})


if __name__ == "__main__":
    main()
