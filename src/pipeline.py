"""Image -> face detection -> crop -> classification -> scores."""
from src.classifier import MODEL_NAME, classify
from src.face_extraction import crop_face, detect_faces


def analyze_image(image_bgr, model_name=MODEL_NAME, max_faces=5):
    """One result per detected face, largest first. An empty list means no face."""
    results = []
    for det in detect_faces(image_bgr)[:max_faces]:
        face = crop_face(image_bgr, det["box"])
        if face.size == 0:
            continue
        scores = classify(face, model_name)
        results.append({
            "box": det["box"],
            "face": face,
            "Real": scores["Real"],
            "Fake": scores["Fake"],
            "verdict": "AI-Manipulated" if scores["Fake"] >= 0.5 else "Real",
        })
    return results
