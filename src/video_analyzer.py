"""Frame-level deepfake screening using the existing extractor and detector."""

from __future__ import annotations

from statistics import fmean
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .detector import DeepfakeDetector
    from .face_extractor import FaceExtractor

ProgressCallback = Callable[[int, int], None]

REAL_THRESHOLD = 0.35
FAKE_THRESHOLD = 0.65
PEAK_THRESHOLD = 0.75
MIN_SCORED_FRAMES = 3
MAX_VIDEO_DURATION_SEC = 30.0
MAX_VIDEO_PIXELS = 1920 * 1080

TIMELINE_COLUMNS = (
    "frame_index",
    "timestamp_sec",
    "has_face",
    "face_confidence",
    "label",
    "confidence",
    "real_prob",
    "fake_prob",
)


def _thumbnail_crop(crop: Any) -> Any:
    if hasattr(crop, "copy") and hasattr(crop, "thumbnail"):
        thumb = crop.copy()
        thumb.thumbnail((360, 360))
        return thumb
    return crop


class VideoAnalyzer:
    """Classify the first (highest-confidence) face in each sampled frame."""

    def analyze_video(
        self,
        video_path: str,
        extractor: FaceExtractor,
        detector: DeepfakeDetector,
        max_frames: int = 8,
        padding: float = 0.40,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Return video metadata, aggregate scores, timeline and top face crops."""
        frame_results, metadata = extractor.extract_faces_from_video(
            video_path,
            max_frames=max_frames,
            padding=padding,
            max_duration_sec=MAX_VIDEO_DURATION_SEC,
            max_pixels=MAX_VIDEO_PIXELS,
            max_faces_per_frame=1,
        )

        timeline: list[dict[str, Any]] = []
        top_faces: list[dict[str, Any]] = []
        scores: list[float] = []
        total_steps = len(frame_results)

        for step, frame in enumerate(frame_results, start=1):
            faces = frame["faces"]
            row: dict[str, Any] = {
                "frame_index": int(frame["frame_index"]),
                "timestamp_sec": float(frame["timestamp_sec"]),
                "has_face": bool(faces),
                "face_confidence": None,
                "label": None,
                "confidence": None,
                "real_prob": None,
                "fake_prob": None,
            }

            if faces:
                face = faces[0]
                prediction = detector.predict_face(face["crop"])
                fake_prob = float(prediction["fake_prob"])
                real_prob = float(prediction["real_prob"])

                row.update(
                    face_confidence=float(face["confidence"]),
                    label=str(prediction["label"]),
                    confidence=float(prediction["confidence"]),
                    real_prob=real_prob,
                    fake_prob=fake_prob,
                )
                scores.append(fake_prob)

                top_faces.append(
                    {
                        "frame_index": row["frame_index"],
                        "timestamp_sec": row["timestamp_sec"],
                        "fake_prob": fake_prob,
                        "real_prob": real_prob,
                        "label": row["label"],
                        "crop": _thumbnail_crop(face["crop"]),
                    }
                )
                top_faces.sort(key=lambda item: item["fake_prob"], reverse=True)
                del top_faces[3:]

            timeline.append(row)
            if progress_callback is not None:
                progress_callback(step, total_steps)

        return {
            "metadata": metadata,
            "summary": self._summarize(scores),
            "timeline": timeline,
            "top_suspicious_faces": top_faces,
        }

    @staticmethod
    def _summarize(scores: list[float]) -> dict[str, Any]:
        """Aggregate only frames for which the detector returned a prediction."""
        if not scores:
            return {
                "mean_fake_prob": None,
                "max_fake_prob": None,
                "min_fake_prob": None,
                "frames_with_faces": 0,
                "suspicious_frame_count": 0,
                "suspicious_frame_ratio": None,
                "overall_verdict": "No faces detected — unable to assess",
                "insufficient_faces": True,
                "peak_warning": False,
            }

        mean = fmean(scores)
        peak = max(scores)
        suspicious_count = sum(score >= FAKE_THRESHOLD for score in scores)
        insufficient = len(scores) < MIN_SCORED_FRAMES

        if insufficient:
            verdict = (
                f"Insufficient face detections ({len(scores)}/{MIN_SCORED_FRAMES} "
                "minimum frames) — manual review recommended"
            )
        elif mean >= FAKE_THRESHOLD:
            verdict = "Likely AI-Manipulated / Fake"
        elif mean <= REAL_THRESHOLD:
            verdict = "Likely Real"
        else:
            verdict = "Uncertain — Manual Review Recommended"

        return {
            "mean_fake_prob": mean,
            "max_fake_prob": peak,
            "min_fake_prob": min(scores),
            "frames_with_faces": len(scores),
            "suspicious_frame_count": suspicious_count,
            "suspicious_frame_ratio": suspicious_count / len(scores),
            "overall_verdict": verdict,
            "insufficient_faces": insufficient,
            "peak_warning": peak >= PEAK_THRESHOLD,
        }