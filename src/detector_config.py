"""Use the same raw fake probabilities as the original Colab CSV.
The vit-v2 input must be softmax index 1 before the correction below.
"""
import math

ENSEMBLE_WEIGHTS = {"tamarillo-small": 0.15, "siglip2": 0.10, "vit-v2": 0.75}
INVERT_VIT_V2 = True
THRESHOLDS = {"low_thresh": 0.07305354710946556, "high_thresh": 0.763770449480847}
PLATT = {"slope": 2.0861333264319657, "intercept": 2.019532653398393}
BINARY_CUTOFF = 0.7312994547011095  # Only for the forced binary benchmark.


def ensemble_fake_prob(raw: dict[str, float]) -> float:
    weighted_logit = 0.0
    for key, weight in ENSEMBLE_WEIGHTS.items():
        p = float(raw[key])
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"Invalid {key} score: {p}")
        if key == "vit-v2" and INVERT_VIT_V2:
            p = 1.0 - p
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        weighted_logit += weight * math.log(p / (1.0 - p))
    z = PLATT["slope"] * min(max(weighted_logit, -math.log(999999)), math.log(999999)) + PLATT["intercept"]
    return 1.0 / (1.0 + math.exp(-z))


def ensemble_verdict(p: float) -> str:
    if p <= THRESHOLDS["low_thresh"]:
        return "Likely Real"
    if p >= THRESHOLDS["high_thresh"]:
        return "Likely AI-Manipulated / Fake"
    return "Uncertain — Manual Review Recommended"
