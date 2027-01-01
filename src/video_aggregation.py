"""Aggregate sampled-frame scores without running detection or inference."""

from dataclasses import dataclass
from math import isclose
from numbers import Real
from statistics import mean

from .classifier import ClassificationResult, InferenceError
from .preprocessing.face_detector import BoundingBox, FaceDetection


@dataclass(frozen=True)
class ScoredVideoFace:
    detection: FaceDetection
    crop_box: BoundingBox
    scores: ClassificationResult

    def __post_init__(self) -> None:
        if not isinstance(self.scores, ClassificationResult):
            raise InferenceError("Classifier must return a ClassificationResult")
        real_score, fake_score = self.scores.real_score, self.scores.fake_score
        if (
            any(
                isinstance(score, bool) or not isinstance(score, Real) or not 0 <= score <= 1
                for score in (real_score, fake_score)
            )
            or not isclose(float(real_score) + float(fake_score), 1.0, rel_tol=0, abs_tol=1e-6)
        ):
            raise InferenceError("Classifier must return finite Real/Fake scores in [0, 1] summing to one")


@dataclass(frozen=True)
class ScoredVideoFrame:
    frame_index: int
    timestamp_seconds: float
    faces: tuple[ScoredVideoFace, ...]

    @property
    def scores(self) -> ClassificationResult | None:
        """Use the highest Fake score, keeping detector order for exact ties."""
        selected = max(self.faces, key=lambda face: face.scores.fake_score, default=None)
        return selected.scores if selected is not None else None


@dataclass(frozen=True)
class PeakFakeScore:
    fake_score: float
    frame_index: int
    timestamp_seconds: float


@dataclass(frozen=True)
class VideoSummary:
    sampled_frames: int
    classified_frames: int
    no_face_frames: int
    classified_faces: int
    detection_coverage: float
    scores: ClassificationResult | None
    peak: PeakFakeScore | None


def aggregate_video_scores(frames: tuple[ScoredVideoFrame, ...]) -> VideoSummary:
    """Average paired scores over face-containing frames with equal frame weight."""
    classified = []
    for frame in frames:
        scores = frame.scores
        if scores is not None:
            classified.append((frame, scores))

    summary_scores = None
    peak = None
    if classified:
        summary_scores = ClassificationResult(
            real_score=mean(float(scores.real_score) for _, scores in classified),
            fake_score=mean(float(scores.fake_score) for _, scores in classified),
        )
        frame, scores = max(
            classified, key=lambda item: (item[1].fake_score, -item[0].frame_index)
        )
        peak = PeakFakeScore(scores.fake_score, frame.frame_index, frame.timestamp_seconds)

    return VideoSummary(
        sampled_frames=len(frames),
        classified_frames=len(classified),
        no_face_frames=len(frames) - len(classified),
        classified_faces=sum(len(frame.faces) for frame in frames),
        detection_coverage=len(classified) / len(frames) if frames else 0.0,
        scores=summary_scores,
        peak=peak,
    )
