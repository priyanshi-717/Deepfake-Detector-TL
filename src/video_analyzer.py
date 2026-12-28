"""Frame-level deepfake analysis using the existing extractor and detector."""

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


class VideoAnalyzer:
    """Classify the first (highest-confidence) face in each sampled frame."""

    def analyze_video(
        self,
        video_path: str,
        extractor: FaceExtractor,
        detector: DeepfakeDetector,
        max_frames: int = 12,
        padding: float = 0.10,
        progress_callback: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        """Return video metadata, aggregate scores, timeline and top face crops.

        Probabilities remain on the 0–1 scale. Missing detections are represented
        by None, not zero, and excluded from aggregate probability statistics.
        Progress is one-based and includes sampled frames without a face.
        """
        frame_results, metadata = extractor.extract_faces_from_video(
            video_path, max_frames=max_frames, padding=padding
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
                # The extractor contract provides the highest-confidence face first.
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
                        "crop": face["crop"],
                    }
                )
                # Keep at most three crops; ties retain sampling order.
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
                "peak_warning": False,
            }

        mean = fmean(scores)
        peak = max(scores)
        suspicious_count = sum(score >= FAKE_THRESHOLD for score in scores)

        if mean >= FAKE_THRESHOLD:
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
            # Separate flag preserves the mean-based three-tier verdict.
            "peak_warning": peak >= PEAK_THRESHOLD,
        }
