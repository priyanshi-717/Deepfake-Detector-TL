"""End-to-end deepfake detection pipeline for images and videos."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

from src.detector import (
    ClassificationPrediction,
    DEFAULT_PRIMARY_MODEL,
    DeepfakeDetector,
    ensemble_predictions,
)
from src.face_detector import DetectedFace, FaceBox, FaceExtractor, draw_face_annotations
from src.forensics import ForensicsReport, analyze_face_forensics
from src.video_utils import VideoMetadata, sample_video_frames


@dataclass(frozen=True)
class FaceAnalysisResult:
    """Predictions and forensic cues for a single detected face (or fallback frame)."""

    face_index: int
    box: FaceBox
    padded_box: FaceBox
    backend: str
    crop: Image.Image
    predictions: dict[str, ClassificationPrediction]
    fake_probability: float
    real_probability: float
    verdict: str
    forensics: ForensicsReport | None = None


@dataclass(frozen=True)
class ImageAnalysisResult:
    """Structured analysis output for a single image."""

    annotated_image: Image.Image
    faces: list[FaceAnalysisResult]
    used_full_frame_fallback: bool
    verdict: str
    fake_probability: float
    real_probability: float
    model_summaries: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class FrameAnalysisResult:
    """Per-frame video detection outcome."""

    frame_index: int
    timestamp_seconds: float
    annotated_frame: Image.Image
    face_crop: Image.Image | None
    backend: str
    used_full_frame_fallback: bool
    predictions: dict[str, ClassificationPrediction]
    fake_probability: float | None
    verdict: str


@dataclass(frozen=True)
class VideoAnalysisResult:
    """Aggregated video deepfake report with temporal frame details."""

    metadata: VideoMetadata
    sampled_frame_count: int
    analyzed_frame_count: int
    aggregation_mode: str
    verdict: str
    fake_probability: float
    real_probability: float
    frame_results: list[FrameAnalysisResult]
    top_suspicious_frames: list[FrameAnalysisResult]
    model_summaries: dict[str, float] = field(default_factory=dict)
    faces_detected_frame_count: int = 0
    duration_truncated: bool = False
    score_std: float = 0.0
    max_frame_delta: float = 0.0
    box_jitter: float = 0.0


def aggregate_frame_scores(scores: Sequence[float], mode: str = "top_k_mean") -> float:
    """Aggregate frame-level fake probabilities into one video-level score."""
    if not scores:
        raise ValueError("Cannot aggregate an empty sequence of frame scores")

    ordered = sorted((float(s) for s in scores), reverse=True)
    if mode == "mean":
        return round(sum(ordered) / len(ordered), 4)
    if mode == "max":
        return round(ordered[0], 4)
    if mode == "top_k_mean":
        k = max(1, math.ceil(len(ordered) * 0.3))
        return round(sum(ordered[:k]) / k, 4)
    raise ValueError(f"Unsupported aggregation mode: {mode}")


def _predict_batch_with_threshold(
    detector: DeepfakeDetector,
    crops: Sequence[Image.Image],
    threshold: float,
) -> list[ClassificationPrediction]:
    """Pass threshold cleanly when supported by the detector implementation."""
    sig = inspect.signature(detector.predict_batch)
    accepts_threshold = "threshold" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_threshold:
        return detector.predict_batch(crops, threshold=threshold)
    return detector.predict_batch(crops)


def _compute_temporal_stats(
    scores: Sequence[float],
    norm_centers: Sequence[tuple[float, float]],
) -> tuple[float, float, float]:
    """Compute score std, max consecutive frame delta, and mean normalized box jitter."""
    if not scores:
        return 0.0, 0.0, 0.0

    mean_score = sum(scores) / len(scores)
    variance = sum((s - mean_score) ** 2 for s in scores) / len(scores)
    score_std = round(math.sqrt(variance), 4)

    max_delta = 0.0
    if len(scores) >= 2:
        max_delta = max(abs(b - a) for a, b in zip(scores, scores[1:]))
    max_frame_delta = round(max_delta, 4)

    box_jitter = 0.0
    if len(norm_centers) >= 2:
        steps = [
            math.hypot(x2 - x1, y2 - y1)
            for (x1, y1), (x2, y2) in zip(norm_centers, norm_centers[1:])
        ]
        box_jitter = round(sum(steps) / len(steps), 4)

    return score_std, max_frame_delta, box_jitter


class DeepfakeAnalyzer:
    """Coordinates face extraction, neural classification, and signal forensics."""

    def __init__(
        self,
        model_keys: Sequence[str] = (DEFAULT_PRIMARY_MODEL,),
        face_extractor: FaceExtractor | None = None,
        detectors: dict[str, DeepfakeDetector] | None = None,
        threshold: float = 0.5,
        device: str | None = None,
        model_weights: dict[str, float] | None = None,
    ) -> None:
        if not model_keys:
            raise ValueError("At least one model key must be provided")

        self.threshold = threshold
        self.face_extractor = face_extractor or FaceExtractor()
        if detectors is not None:
            self.detectors = detectors
        else:
            self.detectors = {
                key: DeepfakeDetector(model_key=key, device=device, threshold=threshold)
                for key in model_keys
            }

        self.model_weights: dict[str, float] | None = None
        if model_weights is not None:
            if any(float(w) < 0.0 for w in model_weights.values()):
                raise ValueError("model_weights values must be non-negative")
            active_total = sum(float(model_weights.get(k, 1.0)) for k in self.detectors)
            if active_total <= 0.0:
                raise ValueError("Sum of model_weights for active detectors must be positive")
            self.model_weights = {k: float(v) for k, v in model_weights.items()}

    def _weights_for(self, keys: Iterable[str]) -> list[float] | None:
        if self.model_weights is None:
            return None
        return [self.model_weights.get(k, 1.0) for k in keys]

    def _box_color(self, verdict: str) -> tuple[int, int, int]:
        return (220, 38, 38) if verdict == "Fake" else (22, 163, 74)

    def _extract_or_fallback(
        self,
        image: Image.Image,
        largest_only: bool = False,
        fallback_to_full_frame: bool = True,
    ) -> tuple[list[DetectedFace], bool]:
        faces = self.face_extractor.detect_faces(image, largest_only=largest_only)
        if faces:
            return faces, False
        if not fallback_to_full_frame:
            return [], False

        rgb = image.convert("RGB")
        full_box = FaceBox(x1=0, y1=0, x2=rgb.width, y2=rgb.height, confidence=1.0)
        return [
            DetectedFace(box=full_box, padded_box=full_box, crop=rgb, backend="full_frame")
        ], True

    def analyze_image(
        self,
        image: Image.Image,
        largest_only: bool = False,
        fallback_to_full_frame: bool = True,
        include_forensics: bool = True,
    ) -> ImageAnalysisResult:
        """Detect faces in an image and classify each face across selected models."""
        detected_faces, used_fallback = self._extract_or_fallback(
            image,
            largest_only=largest_only,
            fallback_to_full_frame=fallback_to_full_frame,
        )
        if not detected_faces:
            return ImageAnalysisResult(
                annotated_image=image.convert("RGB"),
                faces=[],
                used_full_frame_fallback=False,
                verdict="No Face Detected",
                fake_probability=0.0,
                real_probability=0.0,
                model_summaries={},
            )

        crops = [face.crop for face in detected_faces]
        batch_preds = {
            key: _predict_batch_with_threshold(detector, crops, self.threshold)
            for key, detector in self.detectors.items()
        }

        face_results: list[FaceAnalysisResult] = []
        annotations: list[tuple[FaceBox, str, tuple[int, int, int]]] = []

        for idx, face in enumerate(detected_faces):
            per_model = {key: preds[idx] for key, preds in batch_preds.items()}
            fake_prob, real_prob, verdict = ensemble_predictions(
                per_model.values(),
                threshold=self.threshold,
                weights=self._weights_for(per_model.keys()),
            )
            forensics = analyze_face_forensics(face.crop) if include_forensics else None
            face_results.append(
                FaceAnalysisResult(
                    face_index=idx,
                    box=face.box,
                    padded_box=face.padded_box,
                    backend=face.backend,
                    crop=face.crop,
                    predictions=per_model,
                    fake_probability=fake_prob,
                    real_probability=real_prob,
                    verdict=verdict,
                    forensics=forensics,
                )
            )
            label_text = f"Face {idx + 1}: {verdict} ({fake_prob * 100:.1f}% fake)"
            annotations.append((face.box, label_text, self._box_color(verdict)))

        annotated = (
            image.convert("RGB")
            if used_fallback
            else draw_face_annotations(image, annotations)
        )

        # Headline image score and model breakdown both derive from the highest-risk face.
        worst_face = max(face_results, key=lambda f: f.fake_probability)
        model_summaries = {
            key: pred.fake_probability
            for key, pred in worst_face.predictions.items()
        }

        return ImageAnalysisResult(
            annotated_image=annotated,
            faces=face_results,
            used_full_frame_fallback=used_fallback,
            verdict=worst_face.verdict,
            fake_probability=worst_face.fake_probability,
            real_probability=worst_face.real_probability,
            model_summaries=model_summaries,
        )

    def analyze_video(
        self,
        video_path: str | Path,
        num_frames: int = 16,
        aggregation_mode: str = "top_k_mean",
        fallback_to_full_frame: bool = False,
        max_duration_seconds: float | None = 60.0,
        largest_only: bool = True,
    ) -> VideoAnalysisResult:
        """Sample video frames, detect faces, and aggregate temporal scores."""
        metadata, sampled_frames = sample_video_frames(
            video_path,
            num_frames=num_frames,
            max_duration_seconds=max_duration_seconds,
        )

        effective_fps = (
            metadata.fps if (math.isfinite(metadata.fps) and metadata.fps > 0.0) else 25.0
        )
        duration_truncated = False
        if max_duration_seconds is not None and max_duration_seconds > 0:
            if metadata.total_frames > 0:
                duration_truncated = metadata.total_frames > max(
                    1, int(max_duration_seconds * effective_fps)
                )
            elif metadata.duration_seconds > max_duration_seconds:
                duration_truncated = True

        extracted: list[tuple[int, float, Image.Image, list[DetectedFace], bool, list[int]]] = []
        crops: list[Image.Image] = []

        for sampled in sampled_frames:
            faces, used_fallback = self._extract_or_fallback(
                sampled.image,
                largest_only=largest_only,
                fallback_to_full_frame=fallback_to_full_frame,
            )
            crop_indices: list[int] = []
            for face in faces:
                crop_indices.append(len(crops))
                crops.append(face.crop)
            extracted.append(
                (
                    sampled.frame_index,
                    sampled.timestamp_seconds,
                    sampled.image,
                    faces,
                    used_fallback,
                    crop_indices,
                )
            )

        batch_preds = (
            {
                key: _predict_batch_with_threshold(detector, crops, self.threshold)
                for key, detector in self.detectors.items()
            }
            if crops
            else {}
        )

        frame_results: list[FrameAnalysisResult] = []
        usable_scores: list[float] = []
        per_model_scores: dict[str, list[float]] = {key: [] for key in self.detectors}
        norm_centers: list[tuple[float, float]] = []
        faces_detected_frame_count = 0

        for frame_idx, ts, frame_img, faces, used_fallback, crop_indices in extracted:
            if not faces:
                frame_results.append(
                    FrameAnalysisResult(
                        frame_index=frame_idx,
                        timestamp_seconds=ts,
                        annotated_frame=frame_img,
                        face_crop=None,
                        backend="none",
                        used_full_frame_fallback=False,
                        predictions={},
                        fake_probability=None,
                        verdict="No Face",
                    )
                )
                continue

            scored_faces: list[
                tuple[DetectedFace, dict[str, ClassificationPrediction], float, str]
            ] = []
            annotations: list[tuple[FaceBox, str, tuple[int, int, int]]] = []
            for face, crop_idx in zip(faces, crop_indices):
                per_model = {key: preds[crop_idx] for key, preds in batch_preds.items()}
                fake_prob, _, verdict = ensemble_predictions(
                    per_model.values(),
                    threshold=self.threshold,
                    weights=self._weights_for(per_model.keys()),
                )
                scored_faces.append((face, per_model, fake_prob, verdict))
                annotations.append(
                    (face.box, f"{verdict} ({fake_prob * 100:.1f}%)", self._box_color(verdict))
                )

            chosen_face, chosen_models, chosen_fake, chosen_verdict = max(
                scored_faces, key=lambda item: item[2]
            )
            usable_scores.append(chosen_fake)
            for key, pred in chosen_models.items():
                per_model_scores[key].append(pred.fake_probability)

            if not used_fallback:
                faces_detected_frame_count += 1
                frame_w = max(1, frame_img.width)
                frame_h = max(1, frame_img.height)
                cx = (chosen_face.box.x1 + chosen_face.box.x2) / (2.0 * frame_w)
                cy = (chosen_face.box.y1 + chosen_face.box.y2) / (2.0 * frame_h)
                norm_centers.append((cx, cy))

            annotated = (
                frame_img
                if used_fallback
                else draw_face_annotations(frame_img, annotations)
            )
            frame_results.append(
                FrameAnalysisResult(
                    frame_index=frame_idx,
                    timestamp_seconds=ts,
                    annotated_frame=annotated,
                    face_crop=chosen_face.crop,
                    backend=chosen_face.backend,
                    used_full_frame_fallback=used_fallback,
                    predictions=chosen_models,
                    fake_probability=chosen_fake,
                    verdict=chosen_verdict,
                )
            )

        if not usable_scores:
            return VideoAnalysisResult(
                metadata=metadata,
                sampled_frame_count=len(sampled_frames),
                analyzed_frame_count=0,
                aggregation_mode=aggregation_mode,
                verdict="No Face Detected",
                fake_probability=0.0,
                real_probability=0.0,
                frame_results=frame_results,
                top_suspicious_frames=[],
                model_summaries={},
                faces_detected_frame_count=0,
                duration_truncated=duration_truncated,
                score_std=0.0,
                max_frame_delta=0.0,
                box_jitter=0.0,
            )

        agg_fake = aggregate_frame_scores(usable_scores, mode=aggregation_mode)
        agg_real = round(1.0 - agg_fake, 4)
        verdict = "Fake" if agg_fake >= self.threshold else "Real"

        model_summaries = {
            key: aggregate_frame_scores(scores, mode=aggregation_mode)
            for key, scores in per_model_scores.items()
            if scores
        }
        scored_frames = [fr for fr in frame_results if fr.fake_probability is not None]
        top_suspicious = sorted(
            scored_frames,
            key=lambda fr: fr.fake_probability if fr.fake_probability is not None else -1.0,
            reverse=True,
        )[:4]
        score_std, max_frame_delta, box_jitter = _compute_temporal_stats(
            usable_scores, norm_centers
        )

        return VideoAnalysisResult(
            metadata=metadata,
            sampled_frame_count=len(sampled_frames),
            analyzed_frame_count=len(usable_scores),
            aggregation_mode=aggregation_mode,
            verdict=verdict,
            fake_probability=agg_fake,
            real_probability=agg_real,
            frame_results=frame_results,
            top_suspicious_frames=top_suspicious,
            model_summaries=model_summaries,
            faces_detected_frame_count=faces_detected_frame_count,
            duration_truncated=duration_truncated,
            score_std=score_std,
            max_frame_delta=max_frame_delta,
            box_jitter=box_jitter,
        )
