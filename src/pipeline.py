"""End-to-end Week 2 image deepfake detection pipeline."""

from pathlib import Path
import cv2
import numpy as np

from src.face_detect import create_face_detector, crop_face, detect_faces, draw_face_boxes
from src.models import DeepfakeClassifier, EnsembleClassifier


def classify_verdict(p_fake: float, low: float = 0.4, high: float = 0.6) -> str:
    """Map `p_fake` to Real / Uncertain / AI-Manipulated."""
    if p_fake >= high:
        return "AI-Manipulated"
    if p_fake <= low:
        return "Real"
    return "Uncertain"


def analyze_image(
    image_bgr: np.ndarray,
    classifier: DeepfakeClassifier | EnsembleClassifier,
    min_confidence: float = 0.6,
    margin: float = 0.25,
    size: int = 224,
) -> dict:
    """Run Face Detection -> Face Cropping -> Classification on a BGR image.

    Handles no-face and multi-face images cleanly.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {
            "status": "invalid_image",
            "message": "Could not read a valid image.",
            "annotated_rgb": None,
            "faces": [],
            "overall_verdict": None,
            "overall_p_fake": None,
        }

    detector = create_face_detector(min_confidence=min_confidence)
    try:
        detections = detect_faces(image_bgr, detector)
    finally:
        detector.close()

    if not detections:
        return {
            "status": "no_face",
            "message": "No face detected in the image.",
            "annotated_rgb": cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
            "faces": [],
            "overall_verdict": None,
            "overall_p_fake": None,
        }

    annotated_bgr = draw_face_boxes(image_bgr, detections)
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    face_results: list[dict] = []
    for idx, det in enumerate(detections):
        cropped_bgr = crop_face(image_bgr, det[:4], margin=margin, size=size)
        if cropped_bgr is None:
            continue
        face_rgb = cv2.cvtColor(cropped_bgr, cv2.COLOR_BGR2RGB)
        pred = classifier.predict(face_rgb)
        face_results.append(
            {
                "face_index": idx,
                "box": det[:4],
                "det_confidence": det[4],
                "face_rgb": face_rgb,
                "p_real": pred["p_real"],
                "p_fake": pred["p_fake"],
                "verdict": pred["verdict"],
            }
        )

    if not face_results:
        return {
            "status": "no_face",
            "message": "Detected face region was too small or invalid to crop.",
            "annotated_rgb": annotated_rgb,
            "faces": [],
            "overall_verdict": None,
            "overall_p_fake": None,
        }

    overall_p_fake = float(np.mean([f["p_fake"] for f in face_results]))
    overall_verdict = classify_verdict(overall_p_fake)

    return {
        "status": "ok",
        "message": f"Analyzed {len(face_results)} face(s).",
        "annotated_rgb": annotated_rgb,
        "faces": face_results,
        "overall_verdict": overall_verdict,
        "overall_p_fake": overall_p_fake,
    }


def analyze_image_path(
    image_path: str | Path,
    classifier: DeepfakeClassifier | EnsembleClassifier,
    **kwargs,
) -> dict:
    """Load an image from disk and run `analyze_image`."""
    image_bgr = cv2.imread(str(image_path))
    return analyze_image(image_bgr, classifier, **kwargs)
