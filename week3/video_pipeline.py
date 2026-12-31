"""Week 3: sampled frames -> face detection + classification -> one score per video."""
import numpy as np
from pipeline import analyze_image, classify_face

def score_frame(img, detector, processor, model):
    """Fake probability for one frame; returns (score, how)."""
    _, results = analyze_image(img, detector, processor, model)
    if results:
        return float(np.mean([r["scores"]["Fake"] for r in results])), "detected"
    # dataset frames are already tight face crops, so fall back to the whole image
    return classify_face(processor, model, img.convert("RGB"))["Fake"], "whole_image"

def analyze_frames(frames, detector, processor, model):
    scores, hows = [], []
    for img in frames:
        s, how = score_frame(img, detector, processor, model)
        scores.append(s); hows.append(how)
    scores = np.array(scores)
    mean_fake = float(scores.mean())
    return {"verdict": "Fake" if mean_fake >= 0.5 else "Real", "mean_fake": mean_fake,
            "frac_frames_fake": float((scores >= 0.5).mean()), "per_frame": scores.tolist(),
            "whole_image_frames": hows.count("whole_image"), "n_frames": len(scores)}
