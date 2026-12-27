"""End-to-end Week 1 pipeline: Media -> Frames -> Faces -> (B, 3, 224, 224) Tensor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.face_detector import BoundingBox, MediaPipeFaceDetector, bgr_to_rgb
from src.frame_sampler import load_media_frames
from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    crop_face,
    faces_to_batch_tensor,
    resize_face,
)


@dataclass(frozen=True)
class DetectedFace:
    """A detected and preprocessed face linked to its source frame metadata."""

    frame_index: int
    timestamp_sec: float
    face_index: int
    box: BoundingBox
    padded_xyxy: tuple[int, int, int, int]
    crop_rgb: np.ndarray
    resized_rgb: np.ndarray


@dataclass(frozen=True)
class PipelineResult:
    """Output summary of running Stages 1-3 on a single image or video."""

    source_path: Path
    total_frames_sampled: int
    skipped_frames_no_face: int
    faces: list[DetectedFace]
    tensor_batch: torch.Tensor


def extract_faces_from_media(
    media_path: str | Path,
    sample_fps: float = 1.0,
    max_frames: int | None = None,
    padding_ratio: float = 0.20,
    target_size: tuple[int, int] = (224, 224),
    min_detection_confidence: float = 0.5,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    detector: MediaPipeFaceDetector | None = None,
) -> PipelineResult:
    """Run Stage 1 -> Stage 2 -> Stage 3 on an image or short video."""
    path = Path(media_path)
    frames = load_media_frames(path, sample_fps=sample_fps, max_frames=max_frames)

    owns_detector = detector is None
    active_detector = (
        MediaPipeFaceDetector(min_detection_confidence=min_detection_confidence)
        if owns_detector
        else detector
    )

    detected_faces: list[DetectedFace] = []
    skipped_frames = 0

    try:
        for sampled in frames:
            rgb_frame = bgr_to_rgb(sampled.bgr_frame)
            boxes = active_detector.detect_rgb(rgb_frame)
            if not boxes:
                skipped_frames += 1
                continue

            for face_idx, box in enumerate(boxes):
                crop_rgb, padded_xyxy = crop_face(
                    rgb_frame=rgb_frame,
                    box=box,
                    padding_ratio=padding_ratio,
                )
                resized_rgb = resize_face(crop_rgb, target_size=target_size)
                detected_faces.append(
                    DetectedFace(
                        frame_index=sampled.frame_index,
                        timestamp_sec=sampled.timestamp_sec,
                        face_index=face_idx,
                        box=box,
                        padded_xyxy=padded_xyxy,
                        crop_rgb=crop_rgb,
                        resized_rgb=resized_rgb,
                    )
                )
    finally:
        if owns_detector and active_detector is not None:
            active_detector.close()

    tensor_batch = faces_to_batch_tensor(
        [f.resized_rgb for f in detected_faces],
        target_size=target_size,
        mean=mean,
        std=std,
    )

    return PipelineResult(
        source_path=path,
        total_frames_sampled=len(frames),
        skipped_frames_no_face=skipped_frames,
        faces=detected_faces,
        tensor_batch=tensor_batch,
    )


def save_face_crops(result: PipelineResult, output_dir: str | Path) -> list[Path]:
    """Save each resized 224x224 RGB face crop as a PNG file."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for face in result.faces:
        filename = (
            f"frame_{face.frame_index:05d}_t{face.timestamp_sec:05.2f}s_"
            f"face_{face.face_index}.png"
        )
        out_path = out_dir / filename
        bgr_face = cv2.cvtColor(face.resized_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr_face)
        saved_paths.append(out_path)

    return saved_paths


def save_preview_grid(
    result: PipelineResult,
    output_path: str | Path,
    cols: int = 4,
    max_faces: int = 16,
) -> Path | None:
    """Save a Matplotlib grid visualizing extracted face crops and metadata."""
    if not result.faces:
        return None

    faces_to_show = result.faces[:max_faces]
    cols = max(1, min(cols, len(faces_to_show)))
    rows = math.ceil(len(faces_to_show) / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.2))
    axes_array = np.atleast_1d(axes).ravel()

    for ax, face in zip(axes_array, faces_to_show):
        ax.imshow(face.resized_rgb)
        ax.set_title(
            f"f{face.frame_index} ({face.timestamp_sec:.1f}s) "
            f"#{face.face_index}\nconf={face.box.confidence:.2f}",
            fontsize=9,
        )
        ax.axis("off")

    for ax in axes_array[len(faces_to_show) :]:
        ax.axis("off")

    fig.suptitle(
        f"Extracted Faces: {result.source_path.name} "
        f"({len(result.faces)} faces, tensor={tuple(result.tensor_batch.shape)})",
        fontsize=11,
    )
    fig.tight_layout()

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
