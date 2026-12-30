"""Face detection, bounding-box visualization, and cropping utilities.

Primary backend: MediaPipe Tasks FaceDetector (`blaze_face_short_range.tflite`).
Fallback backend: OpenCV Haar Cascade (used when explicitly selected or if the
MediaPipe model file cannot be loaded/downloaded, e.g., offline environments).
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple
import urllib.request

import cv2
import numpy as np

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_MODEL_PATH = Path("models/blaze_face_short_range.tflite")


@dataclass
class DetectedFace:
    """Represents a single detected face region inside an image."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) with padding applied
    raw_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) tight box
    confidence: float
    crop_bgr: np.ndarray
    backend: str


def ensure_mediapipe_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the official MediaPipe BlazeFace model if not already present."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, str(model_path))
    return model_path


def _clamp_bbox(
    x: int,
    y: int,
    fw: int,
    fh: int,
    img_w: int,
    img_h: int,
    padding_ratio: float,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Return (padded_bbox, raw_bbox) clamped cleanly to image bounds."""
    rx1 = max(0, x)
    ry1 = max(0, y)
    rx2 = min(img_w, x + fw)
    ry2 = min(img_h, y + fh)

    pad_w = int(fw * padding_ratio)
    pad_h = int(fh * padding_ratio)
    px1 = max(0, x - pad_w)
    py1 = max(0, y - pad_h)
    px2 = min(img_w, x + fw + pad_w)
    py2 = min(img_h, y + fh + pad_h)

    return (px1, py1, px2, py2), (rx1, ry1, rx2, ry2)


class FaceDetectorWrapper:
    """Unified wrapper around MediaPipe FaceDetector and OpenCV Haar Cascade."""

    def __init__(
        self,
        backend: str = "mediapipe",
        min_confidence: float = 0.5,
        model_path: Path = DEFAULT_MODEL_PATH,
    ) -> None:
        self.requested_backend = backend.lower()
        self.min_confidence = min_confidence
        self.model_path = Path(model_path)
        self.active_backend = ""
        self._mp_detector = None
        self._haar_cascade = None

        if self.requested_backend not in ("mediapipe", "haar"):
            raise ValueError("backend must be 'mediapipe' or 'haar'.")

        if self.requested_backend == "mediapipe":
            try:
                self._init_mediapipe()
                self.active_backend = "mediapipe"
            except Exception as exc:
                print(
                    f"[warn] MediaPipe FaceDetector unavailable ({exc}); "
                    "falling back to OpenCV Haar Cascade."
                )
                self._init_haar()
                self.active_backend = "haar"
        else:
            self._init_haar()
            self.active_backend = "haar"

    def _init_mediapipe(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        model_file = ensure_mediapipe_model(self.model_path)
        options = vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_file)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=self.min_confidence,
        )
        self._mp = mp
        self._mp_detector = vision.FaceDetector.create_from_options(options)

    def _init_haar(self) -> None:
        cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(str(cascade_path))
        if cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade: {cascade_path}")
        self._haar_cascade = cascade

    def detect(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float = 0.2,
    ) -> List[DetectedFace]:
        """Detect faces in a BGR image and return cropped regions sorted left-to-right."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty or invalid.")

        img_h, img_w = image_bgr.shape[:2]
        detected: List[DetectedFace] = []

        if self.active_backend == "mediapipe":
            # MediaPipe expects an RGB uint8 contiguous array.
            image_rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=image_rgb)
            result = self._mp_detector.detect(mp_image)

            for det in result.detections or []:
                bbox = det.bounding_box
                score = float(det.categories[0].score) if det.categories else 1.0
                if score < self.min_confidence:
                    continue
                padded, raw = _clamp_bbox(
                    int(bbox.origin_x),
                    int(bbox.origin_y),
                    int(bbox.width),
                    int(bbox.height),
                    img_w,
                    img_h,
                    padding_ratio,
                )
                px1, py1, px2, py2 = padded
                if px2 <= px1 or py2 <= py1:
                    continue
                detected.append(
                    DetectedFace(
                        bbox=padded,
                        raw_bbox=raw,
                        confidence=score,
                        crop_bgr=image_bgr[py1:py2, px1:px2].copy(),
                        backend="mediapipe",
                    )
                )
        else:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            faces = self._haar_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60),
            )
            for (x, y, fw, fh) in faces:
                padded, raw = _clamp_bbox(
                    int(x), int(y), int(fw), int(fh), img_w, img_h, padding_ratio
                )
                px1, py1, px2, py2 = padded
                if px2 <= px1 or py2 <= py1:
                    continue
                detected.append(
                    DetectedFace(
                        bbox=padded,
                        raw_bbox=raw,
                        confidence=1.0,  # Haar cascade does not output calibrated probability
                        crop_bgr=image_bgr[py1:py2, px1:px2].copy(),
                        backend="haar",
                    )
                )

        # Sort deterministically left-to-right for stable face numbering.
        detected.sort(key=lambda f: (f.bbox[0], f.bbox[1]))
        return detected

    def close(self) -> None:
        if self._mp_detector is not None:
            self._mp_detector.close()
            self._mp_detector = None

    def __enter__(self) -> "FaceDetectorWrapper":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def detect_faces_in_image(
    image_bgr: np.ndarray,
    padding_ratio: float = 0.2,
    min_confidence: float = 0.5,
    backend: str = "mediapipe",
) -> Tuple[List[DetectedFace], str]:
    """Convenience helper that detects faces in a single BGR image.

    Returns:
        (list_of_detected_faces, active_backend_name)
    """
    with FaceDetectorWrapper(backend=backend, min_confidence=min_confidence) as detector:
        faces = detector.detect(image_bgr, padding_ratio=padding_ratio)
        return faces, detector.active_backend


def draw_face_boxes(
    image_bgr: np.ndarray,
    faces: Sequence[DetectedFace],
    labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[Tuple[int, int, int]]] = None,
    show_confidence: bool = True,
) -> np.ndarray:
    """Return a copy of `image_bgr` with bounding boxes and labels drawn."""
    canvas = image_bgr.copy()
    thickness = max(2, int(round(min(canvas.shape[:2]) / 250)))
    font_scale = max(0.5, min(canvas.shape[:2]) / 900.0)

    for idx, face in enumerate(faces):
        x1, y1, x2, y2 = face.bbox
        color = colors[idx] if colors and idx < len(colors) else (0, 200, 80)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        if labels and idx < len(labels):
            text = labels[idx]
        elif show_confidence and face.backend == "mediapipe":
            text = f"Face {idx + 1} ({face.confidence:.2f})"
        else:
            text = f"Face {idx + 1}"

        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y1 = max(0, y1 - th - baseline - 6)
        label_y2 = label_y1 + th + baseline + 6
        label_x2 = min(canvas.shape[1], x1 + tw + 10)
        cv2.rectangle(canvas, (x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            canvas,
            text,
            (x1 + 5, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def detect_and_save_faces(
    frames_dir: str | Path = "outputs/frames",
    faces_dir: str | Path = "outputs/faces",
    annotated_dir: Optional[str | Path] = "outputs/annotated",
    padding_ratio: float = 0.2,
    min_confidence: float = 0.5,
    backend: str = "mediapipe",
    fallback_to_full_frame: bool = False,
) -> dict:
    """Batch-detect faces in extracted frames and save crops (and optional annotated frames)."""
    in_dir = Path(frames_dir)
    out_dir = Path(faces_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ann_dir = Path(annotated_dir) if annotated_dir is not None else None
    if ann_dir is not None:
        ann_dir.mkdir(parents=True, exist_ok=True)

    frame_files = sorted(in_dir.glob("frame_*.jpg"))
    stats = {
        "backend": backend,
        "frames_processed": 0,
        "frames_with_faces": 0,
        "frames_without_faces": 0,
        "faces_saved": 0,
        "fallbacks_saved": 0,
    }

    with FaceDetectorWrapper(backend=backend, min_confidence=min_confidence) as detector:
        stats["backend"] = detector.active_backend
        for frame_path in frame_files:
            img = cv2.imread(str(frame_path))
            if img is None:
                continue

            stats["frames_processed"] += 1
            faces = detector.detect(img, padding_ratio=padding_ratio)

            if not faces:
                stats["frames_without_faces"] += 1
                if fallback_to_full_frame:
                    out_name = f"{frame_path.stem}_full.jpg"
                    cv2.imwrite(str(out_dir / out_name), img)
                    stats["fallbacks_saved"] += 1
                if ann_dir is not None:
                    cv2.imwrite(str(ann_dir / frame_path.name), img)
                continue

            stats["frames_with_faces"] += 1
            for idx, face in enumerate(faces):
                out_name = f"{frame_path.stem}_face_{idx:02d}.jpg"
                cv2.imwrite(str(out_dir / out_name), face.crop_bgr)
                stats["faces_saved"] += 1

            if ann_dir is not None:
                annotated = draw_face_boxes(img, faces)
                cv2.imwrite(str(ann_dir / frame_path.name), annotated)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect, annotate, and crop faces from extracted video frames."
    )
    parser.add_argument("--frames-dir", type=str, default="outputs/frames")
    parser.add_argument("--faces-dir", type=str, default="outputs/faces")
    parser.add_argument("--annotated-dir", type=str, default="outputs/annotated")
    parser.add_argument("--backend", type=str, default="mediapipe", choices=["mediapipe", "haar"])
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--padding-ratio", type=float, default=0.2)
    parser.add_argument("--fallback-full-frame", action="store_true")
    args = parser.parse_args()

    stats = detect_and_save_faces(
        frames_dir=args.frames_dir,
        faces_dir=args.faces_dir,
        annotated_dir=args.annotated_dir,
        padding_ratio=args.padding_ratio,
        min_confidence=args.min_confidence,
        backend=args.backend,
        fallback_to_full_frame=args.fallback_full_frame,
    )
    print(
        f"Done (backend={stats['backend']}) | "
        f"frames={stats['frames_processed']} | "
        f"with_faces={stats['frames_with_faces']} | "
        f"without_faces={stats['frames_without_faces']} | "
        f"faces_saved={stats['faces_saved']} | "
        f"fallbacks_saved={stats['fallbacks_saved']}"
    )


if __name__ == "__main__":
    main()
