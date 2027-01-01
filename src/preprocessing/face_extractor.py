"""Crop detected faces from original RGB images and sampled frames."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import ceil

from .face_detector import (
    BoundingBox, FaceDetection, FaceDetector, _clip_box, _validate_fraction, _validate_rgb,
)
from .image_processor import RGBImage
from .video_processor import SampledFrame

DEFAULT_MARGIN = 0.15


@dataclass(frozen=True)
class FaceCrop:
    image: RGBImage
    detection: FaceDetection
    crop_box: BoundingBox


@dataclass(frozen=True)
class FrameFaces:
    frame_index: int
    timestamp_seconds: float
    faces: tuple[FaceCrop, ...]


def crop_faces(
    image: RGBImage,
    detections: Iterable[FaceDetection],
    *,
    margin: float = DEFAULT_MARGIN,
) -> tuple[FaceCrop, ...]:
    """Expand intersecting boxes by a fraction per side and copy RGB crops.

    Reject malformed or reversed boxes. Skip boxes fully outside the image.
    """
    width, height = _validate_rgb(image)
    _validate_fraction(margin, "margin")
    crops = []
    for detection in detections:
        box = detection.box
        if len(box) != 4 or any(type(value) is not int for value in box):
            raise ValueError("face box must contain four integer coordinates")
        left, top, right, bottom = box
        if left >= right or top >= bottom:
            raise ValueError("face box must have positive width and height")
        if right <= 0 or bottom <= 0 or left >= width or top >= height:
            continue
        pad_x = ceil(margin * (right - left))
        pad_y = ceil(margin * (bottom - top))
        crop_box = _clip_box((left - pad_x, top - pad_y, right + pad_x, bottom + pad_y), width, height)
        x1, y1, x2, y2 = crop_box
        crops.append(FaceCrop(image[y1:y2, x1:x2].copy(), detection, crop_box))
    return tuple(crops)


def extract_frame_faces(
    frames: Iterable[SampledFrame],
    detector: FaceDetector,
    *,
    margin: float = DEFAULT_MARGIN,
) -> Iterator[FrameFaces]:
    """Yield a result for each sampled frame, including frames with no faces."""
    _validate_fraction(margin, "margin")
    for frame in frames:
        faces = crop_faces(frame.image, detector.detect(frame.image), margin=margin)
        yield FrameFaces(frame.frame_index, frame.timestamp_seconds, faces)
