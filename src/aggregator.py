from typing import Any

import numpy as np

_VALID_STRATEGIES = {"mean", "max", "hybrid"}


def aggregate_predictions(
    frame_results: list[dict[str, Any]],
    threshold: float = 0.5,
    strategy: str = "mean",
) -> dict[str, Any]:
    """Aggregate per-frame deepfake probabilities into a single media verdict."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1, got {threshold}")
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"strategy must be one of {sorted(_VALID_STRATEGIES)}, got {strategy!r}")

    if not frame_results:
        return {
            "verdict": "Inconclusive",
            "score": 0.0,
            "confidence": 0.0,
            "mean_fake_prob": 0.0,
            "max_fake_prob": 0.0,
            "fake_frame_ratio": 0.0,
            "frames_analyzed": 0,
            "strategy": strategy,
            "threshold": threshold,
            "per_frame_results": [],
        }

    probs = np.array([float(item["fake_prob"]) for item in frame_results], dtype=float)
    if np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("All fake_prob values must be in [0, 1]")

    mean_fake_prob = float(np.mean(probs))
    max_fake_prob = float(np.max(probs))
    fake_frame_ratio = float(np.mean(probs >= threshold))

    strategy_scores = {
        "mean": mean_fake_prob,
        "max": max_fake_prob,
        "hybrid": 0.7 * mean_fake_prob + 0.3 * max_fake_prob,
    }
    video_fake_score = strategy_scores[strategy]

    verdict = "Fake" if video_fake_score >= threshold else "Real"
    confidence = video_fake_score if verdict == "Fake" else 1.0 - video_fake_score

    return {
        "verdict": verdict,
        "score": round(video_fake_score, 4),
        "confidence": round(confidence, 4),
        "mean_fake_prob": round(mean_fake_prob, 4),
        "max_fake_prob": round(max_fake_prob, 4),
        "fake_frame_ratio": round(fake_frame_ratio, 4),
        "frames_analyzed": len(frame_results),
        "strategy": strategy,
        "threshold": threshold,
        "per_frame_results": list(frame_results),
    }
