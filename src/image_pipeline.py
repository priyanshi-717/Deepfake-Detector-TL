"""Decode an image, extract faces, and score each crop with injected dependencies."""

from dataclasses import dataclass
from os import PathLike
from typing import Protocol

from .classifier import ClassificationResult
from .preprocessing import FaceCrop, FaceDetection, FaceDetectionError, crop_faces, decode_image, load_image
from .preprocessing.image_processor import RGBImage


class Detector(Protocol):
    def detect(self, image: RGBImage) -> tuple[FaceDetection, ...]: ...


class Classifier(Protocol):
    def classify(self, crop: RGBImage) -> ClassificationResult: ...


@dataclass(frozen=True)
class ScoredFace:
    crop: FaceCrop
    scores: ClassificationResult


@dataclass(frozen=True)
class ImageDetectionResult:
    image: RGBImage
    faces: tuple[ScoredFace, ...]


class ImageDetectionPipeline:
    """Reuse a detector and classifier supplied by the caller.

    Calls sharing a YuNet detector must be serialized by the caller.
    """

    def __init__(self, detector: Detector, classifier: Classifier) -> None:
        self._detector = detector
        self._classifier = classifier

    def process(
        self, source: str | PathLike[str] | bytes | bytearray | memoryview
    ) -> ImageDetectionResult:
        """Return decoded RGB and one scored crop per detection, in detector order.

        An empty face tuple means no detections. Input and dependency exceptions
        propagate to the caller. A failed crop or classification aborts the result.
        """
        if isinstance(source, (str, PathLike)):
            image = load_image(source)
        else:
            image = decode_image(source)

        detections = self._detector.detect(image)
        try:
            crops = crop_faces(image, detections)
        except ValueError as exc:
            raise FaceDetectionError("Could not crop the detected face boxes") from exc
        if len(crops) != len(detections):
            raise FaceDetectionError("A detected face box falls outside the image")

        faces = tuple(ScoredFace(crop, self._classifier.classify(crop.image)) for crop in crops)
        return ImageDetectionResult(image, faces)
