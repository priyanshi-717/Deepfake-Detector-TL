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
        self.seen_thresholds: list[float | None] = []

    def predict_batch(
        self,
        images: list[Image.Image],
        threshold: float | None = None,
    ) -> list[ClassificationPrediction]:
        self.seen_thresholds.append(threshold)
        active_t = 0.5 if threshold is None else threshold
        preds = []
        for idx, _ in enumerate(images):
            fake_p = self.scores[idx % len(self.scores)]
            real_p = round(1.0 - fake_p, 4)
            verdict = "Fake" if fake_p >= active_t else "Real"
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
    def __init__(
        self,
        detect_face: bool = True,
        boxes_per_call: list[list[FaceBox]] | None = None,
    ) -> None:
        self.detect_face = detect_face
        self.boxes_per_call = boxes_per_call
        self._call_idx = 0

    def detect_faces(self, image: Image.Image, largest_only: bool = False) -> list[DetectedFace]:
        if not self.detect_face:
            return []
        if self.boxes_per_call is not None:
            boxes = self.boxes_per_call[self._call_idx % len(self.boxes_per_call)]
            self._call_idx += 1
        else:
            boxes = [FaceBox(x1=10, y1=10, x2=90, y2=90, confidence=0.95)]

        if largest_only:
            boxes = sorted(boxes, key=lambda b: b.area, reverse=True)[:1]

        return [
            DetectedFace(
                box=box,
                padded_box=box,
                crop=image.crop((box.x1, box.y1, box.x2, box.y2)),
                backend="stub",
            )
            for box in boxes
        ]


def test_aggregate_frame_scores_modes() -> None:
    scores = [0.1, 0.2, 0.9, 0.8]
    assert aggregate_frame_scores(scores, mode="mean") == 0.5
    assert aggregate_frame_scores(scores, mode="max") == 0.9
    # top 30% of 4 = ceil(1.2) = 2 -> avg(0.9, 0.8) = 0.85
    assert aggregate_frame_scores(scores, mode="top_k_mean") == 0.85

    # 32 frames: ceil(32 * 0.3) = 10 frames (not capped at 5)
    scores_32 = [0.9] * 5 + [0.5] * 5 + [0.0] * 22
    assert aggregate_frame_scores(scores_32, mode="top_k_mean") == 0.7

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


def test_analyze_image_worst_face_summary_weights_and_threshold() -> None:
    img = Image.new("RGB", (160, 160), color=(90, 110, 130))
    two_faces = [
        FaceBox(x1=5, y1=5, x2=65, y2=65, confidence=0.95),
        FaceBox(x1=80, y1=80, x2=140, y2=140, confidence=0.90),
    ]
    d1 = _StubDetector("m1", [0.90, 0.10])
    d2 = _StubDetector("m2", [0.05, 0.88])

    analyzer = DeepfakeAnalyzer(
        model_keys=["m1", "m2"],
        face_extractor=_StubExtractor(detect_face=True, boxes_per_call=[two_faces]),
        detectors={"m1": d1, "m2": d2},
        threshold=0.5,
    )
    res = analyzer.analyze_image(img, include_forensics=False)
    assert res.verdict == "Real"
    assert res.fake_probability == 0.49
    # Summary comes from worst_face (face 1), not cross-face max (0.90, 0.88)
    assert res.model_summaries == {"m1": 0.10, "m2": 0.88}
    assert d1.seen_thresholds == [0.5]

    weighted = DeepfakeAnalyzer(
        model_keys=["m1", "m2"],
        face_extractor=_StubExtractor(detect_face=True, boxes_per_call=[two_faces]),
        detectors={"m1": d1, "m2": d2},
        threshold=0.6,
        model_weights={"m1": 1.0, "m2": 3.0},
    )
    w_res = weighted.analyze_image(img, include_forensics=False)
    assert w_res.fake_probability == 0.685
    assert w_res.verdict == "Fake"
    assert d1.seen_thresholds[-1] == 0.6


def test_analyze_video_end_to_end_and_temporal_consistency(tmp_path: Path) -> None:
    video_path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 120))
    for i in range(10):
        writer.write(np.full((120, 120, 3), fill_value=i * 20, dtype=np.uint8))
    writer.release()

    moving_boxes = [
        [FaceBox(x1=10, y1=10, x2=50, y2=50, confidence=0.95)],
        [FaceBox(x1=34, y1=10, x2=74, y2=50, confidence=0.95)],
        [],  # triggers fallback frame when fallback_to_full_frame=True
        [FaceBox(x1=34, y1=34, x2=74, y2=74, confidence=0.95)],
        [FaceBox(x1=34, y1=34, x2=74, y2=74, confidence=0.95)],
    ]
    analyzer = DeepfakeAnalyzer(
        model_keys=["vit_v2", "siglip_v1"],
        face_extractor=_StubExtractor(detect_face=True, boxes_per_call=moving_boxes),
        detectors={
            "vit_v2": _StubDetector("vit_v2", [0.2, 0.9, 0.8, 0.3, 0.7]),
            "siglip_v1": _StubDetector("siglip_v1", [0.4, 0.7, 0.8, 0.1, 0.9]),
        },
    )

    result = analyzer.analyze_video(
        video_path,
        num_frames=5,
        aggregation_mode="top_k_mean",
        fallback_to_full_frame=True,
        max_duration_seconds=0.6,
    )
    assert result.sampled_frame_count == 5
    assert result.analyzed_frame_count == 5
    assert result.faces_detected_frame_count == 4
    assert result.duration_truncated is True
    assert result.verdict == "Fake"
    assert len(result.top_suspicious_frames) == 4
    assert result.top_suspicious_frames[0].fake_probability >= result.top_suspicious_frames[1].fake_probability
    assert result.score_std > 0.0
    assert result.max_frame_delta > 0.0
    assert result.box_jitter > 0.0


def test_analyze_video_no_faces_and_largest_only_false(tmp_path: Path) -> None:
    video_path = tmp_path / "clip_empty.mp4"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 120))
    for _ in range(6):
        writer.write(np.full((120, 120, 3), 100, dtype=np.uint8))
    writer.release()

    empty_analyzer = DeepfakeAnalyzer(
        model_keys=["m1"],
        face_extractor=_StubExtractor(detect_face=False),
        detectors={"m1": _StubDetector("m1", [0.8])},
    )
    empty_res = empty_analyzer.analyze_video(video_path, num_frames=4, fallback_to_full_frame=False)
    assert empty_res.verdict == "No Face Detected"
    assert empty_res.analyzed_frame_count == 0
    assert empty_res.faces_detected_frame_count == 0
    assert empty_res.score_std == 0.0
    assert empty_res.max_frame_delta == 0.0
    assert empty_res.box_jitter == 0.0

    # Two faces where smaller face has higher fake score -> caught when largest_only=False
    two_faces = [
        FaceBox(x1=5, y1=5, x2=85, y2=85, confidence=0.95),
        FaceBox(x1=90, y1=90, x2=115, y2=115, confidence=0.90),
    ]
    multi_analyzer = DeepfakeAnalyzer(
        model_keys=["m1"],
        face_extractor=_StubExtractor(detect_face=True, boxes_per_call=[two_faces]),
        detectors={"m1": _StubDetector("m1", [0.1, 0.9])},
    )
    multi_res = multi_analyzer.analyze_video(video_path, num_frames=3, largest_only=False)
    assert multi_res.verdict == "Fake"
    assert multi_res.fake_probability == 0.9
