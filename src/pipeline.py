import time
from pathlib import Path
from typing import Any

from src.aggregator import aggregate_predictions
from src.detector import DeepfakeDetector
from src.face_extractor import extract_faces
from src.frame_sampler import load_image, sample_video_frames

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def resolve_media_type(input_path: str | Path) -> tuple[Path, str]:
    """Validate an input path and return `(Path, media_type)`."""
    path = Path(input_path)
    ext = path.suffix.lower()

    if ext in IMAGE_EXTENSIONS:
        media_type = "image"
    elif ext in VIDEO_EXTENSIONS:
        media_type = "video"
    else:
        supported = ", ".join(sorted(IMAGE_EXTENSIONS | VIDEO_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type '{path.suffix or '(none)'}'. Supported formats: {supported}"
        )

    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    return path, media_type


def analyze_media(
    input_path: str | Path,
    detector: DeepfakeDetector | None = None,
    num_frames: int = 12,
    threshold: float = 0.5,
    strategy: str = "hybrid",
    margin: float = 0.2,
    target_size: tuple[int, int] | None = (224, 224),
) -> dict[str, Any]:
    """Run sampling, face extraction, classification, and aggregation on an image or video."""
    path, media_type = resolve_media_type(input_path)
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be strictly between 0 and 1, got {threshold}")

    if detector is None:
        detector = DeepfakeDetector()

    start_time = time.perf_counter()

    if media_type == "image":
        frames = [load_image(path)]
    else:
        frames = sample_video_frames(path, num_frames=num_frames)

    face_crops = []
    face_frame_indices = []
    frames_without_face = 0

    for frame_idx, frame_rgb in enumerate(frames):
        faces = extract_faces(
            frame_rgb,
            margin=margin,
            primary_only=True,
            target_size=target_size,
        )
        if not faces:
            frames_without_face += 1
            continue
        face_crops.append(faces[0])
        face_frame_indices.append(frame_idx)

    predictions = detector.predict_batch(face_crops)
    frame_results = [
        {"frame_index": frame_idx, **pred}
        for frame_idx, pred in zip(face_frame_indices, predictions)
    ]

    summary = aggregate_predictions(
        frame_results,
        threshold=threshold,
        strategy=strategy,
    )
    elapsed = round(time.perf_counter() - start_time, 4)

    return {
        "input_path": str(path),
        "media_type": media_type,
        "model_name": detector.model_name,
        "frames_sampled": len(frames),
        "frames_without_face": frames_without_face,
        "inference_time_sec": elapsed,
        **summary,
    }
