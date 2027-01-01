"""Detect and score faces across a bounded local video sample."""

from dataclasses import dataclass
from os import PathLike

from .image_pipeline import Classifier, Detector
from .preprocessing.face_detector import FaceDetectionError
from .preprocessing.face_extractor import crop_faces
from .preprocessing.video_processor import (
    DEFAULT_SAMPLE_COUNT,
    SampledFrame,
    VideoMetadata,
    sample_video_frames,
)
from .video_aggregation import (
    ScoredVideoFace,
    ScoredVideoFrame,
    VideoSummary,
    aggregate_video_scores,
)


MAX_FACES_PER_FRAME = 10


@dataclass(frozen=True)
class VideoDetectionResult:
    metadata: VideoMetadata
    frames: tuple[ScoredVideoFrame, ...]
    summary: VideoSummary


class VideoDetectionPipeline:
    """Reuse caller-supplied models. Serialize calls that share a YuNet instance."""

    def __init__(self, detector: Detector, classifier: Classifier) -> None:
        self._detector = detector
        self._classifier = classifier

    def process(
        self, path: str | PathLike[str], num_frames: int = DEFAULT_SAMPLE_COUNT
    ) -> VideoDetectionResult:
        """Return metadata and scores after the entire sample succeeds.

        Decode and dependency failures propagate. Frame and crop pixels are
        local to processing and are omitted from the returned result.
        """
        sample = sample_video_frames(path, num_frames)
        frames = tuple(self._score_frame(frame) for frame in sample.frames)
        return VideoDetectionResult(sample.metadata, frames, aggregate_video_scores(frames))

    def _score_frame(self, frame: SampledFrame) -> ScoredVideoFrame:
        detections = self._detector.detect(frame.image)
        if len(detections) > MAX_FACES_PER_FRAME:
            raise FaceDetectionError(
                f"Frame {frame.frame_index} exceeds the {MAX_FACES_PER_FRAME}-face inference limit"
            )
        try:
            crops = crop_faces(frame.image, detections)
        except ValueError as exc:
            raise FaceDetectionError(f"Could not crop detections in frame {frame.frame_index}") from exc
        if len(crops) != len(detections):
            raise FaceDetectionError(f"A detection falls outside frame {frame.frame_index}")

        faces = tuple(
            ScoredVideoFace(crop.detection, crop.crop_box, self._classifier.classify(crop.image))
            for crop in crops
        )
        return ScoredVideoFrame(frame.frame_index, frame.timestamp_seconds, faces)
