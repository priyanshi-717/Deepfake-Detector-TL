from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from src.detector import ClassificationPrediction
from src.face_detector import DetectedFace, FaceBox
from src.pipeline import DeepfakeAnalyzer, aggregate_frame_scores


class _StubDetector:
    def __init__(self, key: str, scores: list[float]) -> None:
        self.key = key
        self.scores = scores

    def predict_batch(self, images: list[Image.Image]) -> list[ClassificationPrediction]:
        preds = []
        for idx, _ in enumerate(images):
            fake_p = self.scores[idx % len(self.scores)]
            real_p = round(1.0 - fake_p, 4)
            verdict = "Fake" if fake_p >= 0.5 else "Real"
            preds.append(
                ClassificationPrediction(
                    model_key=self.key,
                    model_name=f"Stub-{self.key}",
                    label=verdict,
                    fake_probability=fake_p,
                    real_probability=real_p,
                    raw_scores={"Fake": fake_p, "Real": real_p},
                )
            )
        return preds


class _StubExtractor:
    def __init__(self, detect_face: bool = True) -> None:
        self.detect_face = detect_face

    def detect_faces(self, image: Image.Image, largest_only: bool = False) -> list[DetectedFace]:
        if not self.detect_face:
            return []
        box = FaceBox(x1=10, y1=10, x2=90, y2=90, confidence=0.95)
        crop = image.crop((box.x1, box.y1, box.x2, box.y2))
        return [DetectedFace(box=box, padded_box=box, crop=crop, backend="stub")]


def test_aggregate_frame_scores_modes() -> None:
    scores = [0.1, 0.2, 0.9, 0.8]
    assert aggregate_frame_scores(scores, mode="mean") == 0.5
    assert aggregate_frame_scores(scores, mode="max") == 0.9
    # top 30% of 4 = ceil(1.2) = 2 -> avg(0.9, 0.8) = 0.85
    assert aggregate_frame_scores(scores, mode="top_k_mean") == 0.85

    with pytest.raises(ValueError):
        aggregate_frame_scores([], mode="mean")
    with pytest.raises(ValueError):
        aggregate_frame_scores([0.5], mode="unknown")


def test_analyze_image_no_face_strict_vs_fallback() -> None:
    img = Image.new("RGB", (128, 128), color=(100, 120, 140))
    analyzer = DeepfakeAnalyzer(
        model_keys=["vit_v2", "siglip_v1"],
        face_extractor=_StubExtractor(detect_face=False),
        detectors={
            "vit_v2": _StubDetector("vit_v2", [0.8]),
            "siglip_v1": _StubDetector("siglip_v1", [0.6]),
        },
    )

    strict = analyzer.analyze_image(img, fallback_to_full_frame=False)
    assert strict.verdict == "No Face Detected"
    assert strict.faces == []

    fallback = analyzer.analyze_image(img, fallback_to_full_frame=True)
    assert fallback.used_full_frame_fallback is True
    assert fallback.verdict == "Fake"
    assert fallback.fake_probability == 0.7


def test_analyze_video_end_to_end_with_stubs(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 120))
    for i in range(10):
        writer.write(np.full((120, 120, 3), fill_value=i * 20, dtype=np.uint8))
    writer.release()

    analyzer = DeepfakeAnalyzer(
        model_keys=["vit_v2", "siglip_v1"],
        face_extractor=_StubExtractor(detect_face=True),
        detectors={
            "vit_v2": _StubDetector("vit_v2", [0.2, 0.9, 0.8, 0.3, 0.7]),
            "siglip_v1": _StubDetector("siglip_v1", [0.4, 0.7, 0.8, 0.1, 0.9]),
        },
    )

    result = analyzer.analyze_video(video_path, num_frames=5, aggregation_mode="top_k_mean")
    assert result.sampled_frame_count == 5
    assert result.analyzed_frame_count == 5
    assert result.verdict == "Fake"
    assert len(result.top_suspicious_frames) == 4
    assert result.top_suspicious_frames[0].fake_probability >= result.top_suspicious_frames[1].fake_probability
