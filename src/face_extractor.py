"""MediaPipe Tasks face extraction pipeline for images and short videos."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Iterator
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

BLAZE_FACE_MODEL_URL = (
    "https://huggingface.co/litert-community/"
    "MediaPipe-FaceDetector-BlazeFace-Full-Range/resolve/main/blaze_face_full_range.tflite"
)
YUNET_MODEL_URL = (
    "https://huggingface.co/opencv/"
    "face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
)
DEFAULT_MODEL_CACHE_DIR = Path.home() / ".cache" / "deepfake_detector"
MODEL_FILENAME = "blaze_face_full_range.tflite"
YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
_SEQUENTIAL_SCAN_THRESHOLD = 500
DEFAULT_DETECTION_MAX_DIM = 720
ALLOWED_VIDEO_EXTS: tuple[str, ...] = (".mp4",)
MAX_VIDEO_UPLOAD_MB: float = 50.0
MAX_VIDEO_DURATION_SEC: float = 60.0


@dataclass
class ExtractedFace:
    """Single cropped face region and metadata produced by face extraction."""

    crop_rgb: np.ndarray
    bbox: tuple[int, int, int, int]
    confidence: float
    frame_index: int | None = None
    timestamp_sec: float | None = None
    sharpness: float = 0.0


def _ensure_cached_model_file(
    filename: str,
    model_url: str,
    cache_dir: str | Path | None = None,
    timeout_sec: float = 30.0,
    tmp_prefix: str = "model_",
) -> Path:
    """Download and atomically cache a binary face-detector model outside the Git repo."""
    target_dir = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else DEFAULT_MODEL_CACHE_DIR.expanduser().resolve()
    )
    model_path = target_dir / filename
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    target_dir.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        model_url,
        headers={"User-Agent": "deepfake-detector-face-extractor/1.0"},
    )
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=tmp_prefix,
        suffix=".part",
        dir=str(target_dir),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(tmp_fd, "wb") as out_file:
            with urllib.request.urlopen(request, timeout=timeout_sec) as response:
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)
        if tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded empty model file from {model_url}")
        tmp_path.replace(model_path)
        return model_path
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        if isinstance(exc, RuntimeError):
            raise
        raise RuntimeError(
            f"Failed to download face detector model from {model_url}: {exc}"
        ) from exc


def ensure_face_detector_model(
    cache_dir: str | Path | None = None,
    model_url: str = BLAZE_FACE_MODEL_URL,
    timeout_sec: float = 30.0,
) -> Path:
    """Ensure ``blaze_face_full_range.tflite`` exists in a local cache directory."""
    return _ensure_cached_model_file(
        filename=MODEL_FILENAME,
        model_url=model_url,
        cache_dir=cache_dir,
        timeout_sec=timeout_sec,
        tmp_prefix="blaze_face_",
    )


def ensure_yunet_detector_model(
    cache_dir: str | Path | None = None,
    model_url: str = YUNET_MODEL_URL,
    timeout_sec: float = 30.0,
) -> Path:
    """Ensure ``face_detection_yunet_2023mar.onnx`` exists for EGL-free Linux fallback."""
    return _ensure_cached_model_file(
        filename=YUNET_MODEL_FILENAME,
        model_url=model_url,
        cache_dir=cache_dir,
        timeout_sec=timeout_sec,
        tmp_prefix="yunet_",
    )


def clamp_and_pad_bbox(
    origin_x: int | float,
    origin_y: int | float,
    box_width: int | float,
    box_height: int | float,
    image_width: int,
    image_height: int,
    padding_ratio: float = 0.25,
) -> tuple[int, int, int, int] | None:
    """Expand a bounding box by ``padding_ratio`` and clamp to image boundaries.

    Args:
        origin_x: Top-left x coordinate of the raw face bounding box.
        origin_y: Top-left y coordinate of the raw face bounding box.
        box_width: Width of the raw face bounding box in pixels.
        box_height: Height of the raw face bounding box in pixels.
        image_width: Width of the source image in pixels.
        image_height: Height of the source image in pixels.
        padding_ratio: Fractional margin added to each side of the box.

    Returns:
        ``(x1, y1, x2, y2)`` satisfying ``0 <= x1 < x2 <= image_width`` and
        ``0 <= y1 < y2 <= image_height``, or ``None`` if the box is degenerate
        or lies completely outside the image.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({image_width}, {image_height})"
        )
    if padding_ratio < 0.0:
        raise ValueError(f"padding_ratio must be >= 0.0, got {padding_ratio}")

    values = (float(origin_x), float(origin_y), float(box_width), float(box_height))
    if not all(math.isfinite(val) for val in values):
        return None
    ox, oy, bw, bh = values
    if bw <= 0.0 or bh <= 0.0:
        return None

    pad_x = bw * float(padding_ratio)
    pad_y = bh * float(padding_ratio)

    x1 = max(0, int(math.floor(ox - pad_x)))
    y1 = max(0, int(math.floor(oy - pad_y)))
    x2 = min(image_width, int(math.ceil(ox + bw + pad_x)))
    y2 = min(image_height, int(math.ceil(oy + bh + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def compute_laplacian_sharpness(rgb_crop: np.ndarray) -> float:
    """Return focus sharpness as the variance of the grayscale Laplacian."""
    if rgb_crop.size == 0 or rgb_crop.shape[0] < 1 or rgb_crop.shape[1] < 1:
        return 0.0
    if rgb_crop.ndim == 3 and rgb_crop.shape[2] == 3:
        gray = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2GRAY)
    elif rgb_crop.ndim == 2:
        gray = rgb_crop
    else:
        raise ValueError(f"Expected 2D or 3D RGB array, got shape={rgb_crop.shape}")
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def validate_video_upload(
    video_path: str | Path,
    allowed_exts: tuple[str, ...] = ALLOWED_VIDEO_EXTS,
    max_size_mb: float = MAX_VIDEO_UPLOAD_MB,
    max_duration_sec: float = MAX_VIDEO_DURATION_SEC,
) -> dict[str, float | str]:
    """Validate an uploaded video against format (.mp4), size, and duration guardrails.

    Returns a summary dictionary containing ``path``, ``size_mb``, ``fps``,
    ``total_frames``, and ``duration_sec``.
    """
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Video path is not a file: {path}")

    ext = path.suffix.lower()
    allowed_norm = tuple(e.lower() if e.startswith(".") else f".{e.lower()}" for e in allowed_exts)
    if ext not in allowed_norm:
        raise ValueError(
            f"Unsupported video format '{ext or '<none>'}'. Only {', '.join(allowed_norm)} files are accepted."
        )

    byte_size = path.stat().st_size
    if byte_size == 0:
        raise ValueError(f"Video file is empty: {path}")
    size_mb = float(byte_size / (1024.0 * 1024.0))
    if size_mb > max_size_mb:
        raise ValueError(
            f"Video file is too large ({size_mb:.1f} MB). Maximum allowed size is {max_size_mb:.0f} MB."
        )

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Unable to open video file: {path}")
    try:
        raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 0.0
        duration_sec = float(raw_total / fps) if (raw_total > 0 and fps > 0.0) else 0.0
        if duration_sec > max_duration_sec:
            raise ValueError(
                f"Video duration ({duration_sec:.1f}s) exceeds the {max_duration_sec:.0f}s limit."
            )
    finally:
        cap.release()

    return {
        "path": str(path),
        "size_mb": round(size_mb, 3),
        "fps": fps,
        "total_frames": float(raw_total),
        "duration_sec": round(duration_sec, 3),
    }


def _to_contiguous_uint8_rgb(rgb_image: np.ndarray) -> np.ndarray:
    """Validate an RGB image array and return a C-contiguous uint8 copy."""
    if not isinstance(rgb_image, np.ndarray):
        raise TypeError("rgb_image must be a numpy.ndarray")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image with shape (H, W, 3), got shape={rgb_image.shape}"
        )
    if rgb_image.shape[0] == 0 or rgb_image.shape[1] == 0:
        raise ValueError(
            f"RGB image must have non-zero height and width, got shape={rgb_image.shape}"
        )

    if rgb_image.dtype == np.uint8:
        return np.ascontiguousarray(rgb_image)
    if np.issubdtype(rgb_image.dtype, np.floating):
        min_val = float(np.min(rgb_image))
        max_val = float(np.max(rgb_image))
        if min_val >= 0.0 and max_val <= 1.0:
            scaled = (rgb_image * 255.0).round().clip(0.0, 255.0).astype(np.uint8)
            return np.ascontiguousarray(scaled)
    return np.ascontiguousarray(np.clip(rgb_image, 0, 255).astype(np.uint8))


def _select_sample_indices(total_frames: int, num_frames: int) -> list[int]:
    """Return sorted unique frame indices spaced uniformly over ``[0, total_frames - 1]``."""
    target_count = min(num_frames, total_frames)
    raw_indices = np.linspace(0, total_frames - 1, num=target_count, dtype=int)
    return sorted(set(int(idx) for idx in raw_indices.tolist()))


def _iter_known_total_frames(
    cap: cv2.VideoCapture,
    total_frames: int,
    num_frames: int,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield uniformly sampled ``(frame_index, bgr_frame)`` pairs from an open capture."""
    target_indices = _select_sample_indices(total_frames, num_frames)
    if not target_indices:
        return

    if total_frames <= _SEQUENTIAL_SCAN_THRESHOLD:
        # Sequential grab/retrieve avoids codec keyframe seek drift on short clips.
        target_set = set(target_indices)
        max_target_idx = target_indices[-1]
        for current_idx in range(max_target_idx + 1):
            if not cap.grab():
                break
            if current_idx not in target_set:
                continue
            retrieved, bgr_frame = cap.retrieve()
            if retrieved and bgr_frame is not None and bgr_frame.size > 0:
                yield (current_idx, bgr_frame)
        return

    for frame_idx in target_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        retrieved, bgr_frame = cap.read()
        if retrieved and bgr_frame is not None and bgr_frame.size > 0:
            yield (frame_idx, bgr_frame)


def _read_all_frames(cap: cv2.VideoCapture) -> list[np.ndarray]:
    """Decode all readable frames sequentially when frame count metadata is missing."""
    frames: list[np.ndarray] = []
    while True:
        retrieved, bgr_frame = cap.read()
        if not retrieved or bgr_frame is None or bgr_frame.size == 0:
            break
        frames.append(bgr_frame)
    return frames


class MediaPipeFaceExtractor:
    """Context-manager friendly face detector and cropper built on MediaPipe Tasks.

    Uses ``mediapipe.tasks.python.vision.FaceDetector`` in ``IMAGE`` mode so a
    single instance safely processes independent photos and sampled video frames.
    """

    def __init__(
        self,
        min_detection_confidence: float = 0.4,
        padding_ratio: float = 0.25,
        output_size: tuple[int, int] | None = (224, 224),
        model_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        min_face_size: int = 20,
        detection_max_dim: int | None = DEFAULT_DETECTION_MAX_DIM,
    ) -> None:
        """Initialize face-extraction configuration.

        Args:
            min_detection_confidence: Minimum BlazeFace score in ``[0.0, 1.0]``.
            padding_ratio: Margin added around each side of the detected box to
                preserve jawline, chin, and hairline blending artifacts.
            output_size: Optional ``(width, height)`` resize target for each crop;
                if ``None``, keeps native cropped pixel dimensions.
            model_path: Optional explicit path to a ``.tflite`` face detector model.
            cache_dir: Optional directory for lazy model caching when ``model_path``
                is ``None`` (defaults to ``~/.cache/deepfake_detector``).
            min_face_size: Minimum raw bounding-box width and height (in pixels)
                required to keep a detection, filtering out tiny background faces.
            detection_max_dim: Optional maximum width/height used only when running
                BlazeFace detection on oversized images/frames; crops are always sliced
                from the original full-resolution RGB input.
        """
        if not (0.0 <= min_detection_confidence <= 1.0):
            raise ValueError(
                "min_detection_confidence must be in [0.0, 1.0], "
                f"got {min_detection_confidence}"
            )
        if padding_ratio < 0.0:
            raise ValueError(f"padding_ratio must be >= 0.0, got {padding_ratio}")
        if min_face_size < 0:
            raise ValueError(f"min_face_size must be >= 0, got {min_face_size}")
        if detection_max_dim is not None and int(detection_max_dim) <= 0:
            raise ValueError(
                f"detection_max_dim must be positive or None, got {detection_max_dim}"
            )

        normalized_output_size: tuple[int, int] | None = None
        if output_size is not None:
            if (
                len(output_size) != 2
                or int(output_size[0]) <= 0
                or int(output_size[1]) <= 0
            ):
                raise ValueError(
                    "output_size must be a positive (width, height) tuple or None, "
                    f"got {output_size}"
                )
            normalized_output_size = (int(output_size[0]), int(output_size[1]))

        self.min_detection_confidence = float(min_detection_confidence)
        self.padding_ratio = float(padding_ratio)
        self.output_size = normalized_output_size
        self._model_path = Path(model_path) if model_path is not None else None
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.min_face_size = int(min_face_size)
        self.detection_max_dim = int(detection_max_dim) if detection_max_dim is not None else None
        self._detector: mp_vision.FaceDetector | None = None
        self._yunet_detector: Any | None = None
        self._use_yunet_fallback: bool = False
        self._yunet_lock = threading.Lock()

    def _get_detector(self) -> mp_vision.FaceDetector:
        """Lazily create and reuse the MediaPipe Tasks ``FaceDetector`` instance."""
        if self._detector is None:
            if self._model_path is not None:
                resolved_model = self._model_path.expanduser().resolve()
                if not resolved_model.is_file():
                    raise FileNotFoundError(
                        f"Face detector model not found: {resolved_model}"
                    )
            else:
                resolved_model = ensure_face_detector_model(cache_dir=self._cache_dir)

            base_options = mp_python.BaseOptions(model_asset_path=str(resolved_model))
            options = mp_vision.FaceDetectorOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=self.min_detection_confidence,
            )
            self._detector = mp_vision.FaceDetector.create_from_options(options)
        return self._detector

    def _get_yunet_detector(self) -> Any:
        """Lazily create the OpenCV YuNet detector for headless Linux hosts lacking libEGL."""
        if self._yunet_detector is None:
            yunet_path = ensure_yunet_detector_model(cache_dir=self._cache_dir)
            self._yunet_detector = cv2.FaceDetectorYN.create(
                str(yunet_path),
                "",
                (320, 320),
                self.min_detection_confidence,
                0.3,
                5000,
            )
        return self._yunet_detector

    def _detect_raw_boxes(self, det_rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Run MediaPipe BlazeFace, falling back to OpenCV YuNet if libEGL/GL is absent."""
        if not self._use_yunet_fallback:
            try:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=det_rgb)
                detection_result = self._get_detector().detect(mp_image)
                raw_boxes: list[tuple[float, float, float, float, float]] = []
                for detection in detection_result.detections or []:
                    bbox_obj = detection.bounding_box
                    if bbox_obj is None:
                        continue
                    conf = float(detection.categories[0].score) if detection.categories else 0.0
                    raw_boxes.append(
                        (
                            float(bbox_obj.origin_x),
                            float(bbox_obj.origin_y),
                            float(bbox_obj.width),
                            float(bbox_obj.height),
                            conf,
                        )
                    )
                return raw_boxes
            except OSError:
                self._use_yunet_fallback = True
                if self._detector is not None:
                    try:
                        self._detector.close()
                    except Exception:
                        pass
                    self._detector = None

        det_bgr = cv2.cvtColor(det_rgb, cv2.COLOR_RGB2BGR)
        det_h, det_w = det_bgr.shape[:2]
        with self._yunet_lock:
            yunet = self._get_yunet_detector()
            yunet.setInputSize((det_w, det_h))
            _, yunet_faces = yunet.detect(det_bgr)

        raw_boxes = []
        if yunet_faces is not None:
            for row in yunet_faces:
                raw_boxes.append((float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[-1])))
        return raw_boxes

    def close(self) -> None:
        """Release underlying face detector resources."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._yunet_detector = None

    def __enter__(self) -> MediaPipeFaceExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def extract_from_rgb(
        self,
        rgb_image: np.ndarray,
        frame_index: int | None = None,
        timestamp_sec: float | None = None,
    ) -> list[ExtractedFace]:
        """Detect, pad, crop, and score all faces in an RGB image array.

        Returns an empty list cleanly when zero faces are detected.
        """
        rgb_uint8 = _to_contiguous_uint8_rgb(rgb_image)
        height, width = rgb_uint8.shape[:2]

        # Downscale oversized frames strictly for coordinate detection;
        # face crops below are still sliced from full-resolution rgb_uint8.
        det_rgb = rgb_uint8
        scale = 1.0
        if self.detection_max_dim is not None and max(width, height) > self.detection_max_dim:
            scale = float(self.detection_max_dim) / float(max(width, height))
            det_w = max(2, int(round(width * scale)))
            det_h = max(2, int(round(height * scale)))
            det_rgb = np.ascontiguousarray(cv2.resize(rgb_uint8, (det_w, det_h), interpolation=cv2.INTER_AREA))

        raw_boxes = self._detect_raw_boxes(det_rgb)

        inv_scale = 1.0 / scale
        faces: list[ExtractedFace] = []
        for raw_x, raw_y, raw_w, raw_h, confidence in raw_boxes:
            orig_x = raw_x * inv_scale
            orig_y = raw_y * inv_scale
            box_w = raw_w * inv_scale
            box_h = raw_h * inv_scale
            if self.min_face_size > 0 and min(box_w, box_h) < self.min_face_size:
                continue

            padded_bbox = clamp_and_pad_bbox(
                origin_x=orig_x,
                origin_y=orig_y,
                box_width=box_w,
                box_height=box_h,
                image_width=width,
                image_height=height,
                padding_ratio=self.padding_ratio,
            )
            if padded_bbox is None:
                continue

            x1, y1, x2, y2 = padded_bbox
            crop = rgb_uint8[y1:y2, x1:x2].copy()
            sharpness = compute_laplacian_sharpness(crop)

            if self.output_size is not None:
                target_w, target_h = self.output_size
                crop_h, crop_w = crop.shape[:2]
                if (crop_w, crop_h) != (target_w, target_h):
                    interpolation = (
                        cv2.INTER_AREA
                        if (crop_w > target_w or crop_h > target_h)
                        else cv2.INTER_LINEAR
                    )
                    crop = cv2.resize(
                        crop,
                        (target_w, target_h),
                        interpolation=interpolation,
                    )

            faces.append(
                ExtractedFace(
                    crop_rgb=crop,
                    bbox=padded_bbox,
                    confidence=confidence,
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    sharpness=sharpness,
                )
            )

        faces.sort(key=lambda face: face.confidence, reverse=True)
        return faces

    def extract_from_image(self, image_path: str | Path) -> list[ExtractedFace]:
        """Load an image file from disk and extract all detected faces."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Image path is not a file: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Image file is empty: {path}")

        bgr_image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr_image is None:
            raw_bytes = path.read_bytes()
            if raw_bytes:
                bgr_image = cv2.imdecode(
                    np.frombuffer(raw_bytes, dtype=np.uint8),
                    cv2.IMREAD_COLOR,
                )
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError(f"Unable to decode image file: {path}")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        return self.extract_from_rgb(rgb_image, frame_index=None, timestamp_sec=None)

    def extract_from_video(
        self,
        video_path: str | Path,
        num_frames: int = 16,
        max_faces_per_frame: int = 3,
        save_frames_dir: str | Path | None = None,
        save_faces_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Sample up to ``num_frames`` uniformly from a video and extract faces.

        Args:
            video_path: Path to the input video file.
            num_frames: Number of uniformly spaced frames to sample.
            max_faces_per_frame: Maximum top-confidence faces kept per frame.
            save_frames_dir: Optional directory to save each sampled raw frame as ``.jpg``.
            save_faces_dir: Optional directory to save each cropped face as ``.jpg``.

        Returns:
            Dictionary containing:
            - ``"faces"``: ``list[ExtractedFace]`` across sampled frames
            - ``"sampled_frames"``: number of sampled frames successfully decoded
            - ``"total_frames"``: total frame count reported or decoded
            - ``"fps"``: video frames per second (``0.0`` if unavailable)
            - ``"frames_without_faces"``: count of sampled frames with zero faces
            - ``"saved_frame_paths"``: ``list[Path]`` of saved raw frames
            - ``"saved_face_paths"``: ``list[Path]`` of saved face crops
        """
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames}")
        if max_faces_per_frame < 1:
            raise ValueError(
                f"max_faces_per_frame must be >= 1, got {max_faces_per_frame}"
            )

        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Video path is not a file: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Video file is empty: {path}")

        frames_out_dir = Path(save_frames_dir) if save_frames_dir is not None else None
        faces_out_dir = Path(save_faces_dir) if save_faces_dir is not None else None
        if frames_out_dir is not None:
            frames_out_dir.mkdir(parents=True, exist_ok=True)
        if faces_out_dir is not None:
            faces_out_dir.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Unable to open video file: {path}")

        try:
            raw_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
            fps = raw_fps if (math.isfinite(raw_fps) and raw_fps > 0.0) else 0.0

            if raw_total > 0:
                total_frames = raw_total
                frame_iter: Iterator[tuple[int, np.ndarray]] = _iter_known_total_frames(
                    cap,
                    total_frames=total_frames,
                    num_frames=num_frames,
                )
            else:
                decoded_frames = _read_all_frames(cap)
                total_frames = len(decoded_frames)
                sample_indices = (
                    _select_sample_indices(total_frames, num_frames)
                    if total_frames > 0
                    else []
                )
                frame_iter = ((idx, decoded_frames[idx]) for idx in sample_indices)

            all_faces: list[ExtractedFace] = []
            saved_frame_paths: list[Path] = []
            saved_face_paths: list[Path] = []
            sampled_frames = 0
            frames_without_faces = 0

            for frame_idx, bgr_frame in frame_iter:
                sampled_frames += 1
                if frames_out_dir is not None:
                    frame_file = frames_out_dir / f"frame_{frame_idx:05d}.jpg"
                    if cv2.imwrite(str(frame_file), bgr_frame):
                        saved_frame_paths.append(frame_file)

                timestamp_sec = float(frame_idx / fps) if fps > 0.0 else None
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                frame_faces = self.extract_from_rgb(
                    rgb_frame,
                    frame_index=frame_idx,
                    timestamp_sec=timestamp_sec,
                )
                if not frame_faces:
                    frames_without_faces += 1
                else:
                    kept_faces = frame_faces[:max_faces_per_frame]
                    all_faces.extend(kept_faces)
                    if faces_out_dir is not None:
                        for face_rank, face in enumerate(kept_faces, start=1):
                            face_file = (
                                faces_out_dir
                                / f"frame_{frame_idx:05d}_face_{face_rank}.jpg"
                            )
                            face_bgr = cv2.cvtColor(face.crop_rgb, cv2.COLOR_RGB2BGR)
                            if cv2.imwrite(str(face_file), face_bgr):
                                saved_face_paths.append(face_file)

            if sampled_frames == 0:
                raise ValueError(f"Video contains no readable frames: {path}")

            return {
                "faces": all_faces,
                "sampled_frames": sampled_frames,
                "total_frames": total_frames,
                "fps": fps,
                "frames_without_faces": frames_without_faces,
                "saved_frame_paths": saved_frame_paths,
                "saved_face_paths": saved_face_paths,
            }
        finally:
            cap.release()
