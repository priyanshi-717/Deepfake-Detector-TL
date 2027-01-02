"""Week 1 face detection and cropping module using MediaPipe Tasks (BlazeFace)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

BLAZEFACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
DEFAULT_MODEL_PATH = Path("models/blaze_face_short_range.tflite")


@dataclass
class DetectedFace:
    """Stores a detected face's padded bounding box, confidence score, and RGB crop."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixel coordinates
    raw_bbox: tuple[int, int, int, int]
    confidence: float
    crop_rgb: np.ndarray


def ensure_model_file(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the official BlazeFace short-range TFLite model if missing."""
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading BlazeFace model to {model_path}...")
    try:
        urllib.request.urlretrieve(BLAZEFACE_MODEL_URL, str(model_path))
    except Exception as exc:
        if model_path.exists():
            model_path.unlink()
        raise RuntimeError(
            f"Failed to download MediaPipe model from {BLAZEFACE_MODEL_URL}: {exc}"
        ) from exc
    return model_path


class FaceDetectorPipeline:
    """Reusable MediaPipe Tasks face detector supporting 0, 1, or multiple faces."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        min_detection_confidence: float = 0.5,
        crop_margin: float = 0.2,
    ) -> None:
        if not 0.0 <= min_detection_confidence <= 1.0:
            raise ValueError("min_detection_confidence must be in [0.0, 1.0]")
        if crop_margin < 0.0:
            raise ValueError("crop_margin must be >= 0.0")

        resolved_model = ensure_model_file(model_path)
        self.crop_margin = crop_margin
        options = vision.FaceDetectorOptions(
            base_options=python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=min_detection_confidence,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect_faces(self, image_rgb: np.ndarray) -> list[DetectedFace]:
        """Detect and crop all faces in an (H, W, 3) RGB uint8 image."""
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected an (H, W, 3) RGB image, got shape {image_rgb.shape}")

        img_h, img_w = image_rgb.shape[:2]
        contiguous_rgb = np.ascontiguousarray(image_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=contiguous_rgb)
        result = self._detector.detect(mp_image)

        faces: list[DetectedFace] = []
        for detection in result.detections:
            box = detection.bounding_box
            raw_x1 = max(0, int(box.origin_x))
            raw_y1 = max(0, int(box.origin_y))
            raw_x2 = min(img_w, int(box.origin_x + box.width))
            raw_y2 = min(img_h, int(box.origin_y + box.height))
            if raw_x2 <= raw_x1 or raw_y2 <= raw_y1:
                continue

            # Pad the box so deepfake classifiers can see forehead, jaw, and hairline cues.
            pad_x = int((raw_x2 - raw_x1) * self.crop_margin)
            pad_y = int((raw_y2 - raw_y1) * self.crop_margin)
            x1 = max(0, raw_x1 - pad_x)
            y1 = max(0, raw_y1 - pad_y)
            x2 = min(img_w, raw_x2 + pad_x)
            y2 = min(img_h, raw_y2 + pad_y)

            confidence = float(detection.categories[0].score) if detection.categories else 0.0
            crop = contiguous_rgb[y1:y2, x1:x2].copy()
            faces.append(
                DetectedFace(
                    bbox=(x1, y1, x2, y2),
                    raw_bbox=(raw_x1, raw_y1, raw_x2, raw_y2),
                    confidence=confidence,
                    crop_rgb=crop,
                )
            )

        faces.sort(key=lambda face: face.confidence, reverse=True)
        return faces

    def close(self) -> None:
        self._detector.close()

    def __enter__(self) -> FaceDetectorPipeline:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def draw_detections(image_rgb: np.ndarray, faces: list[DetectedFace]) -> np.ndarray:
    """Return a copy of the RGB image with bounding boxes and confidence labels drawn."""
    annotated = image_rgb.copy()
    for idx, face in enumerate(faces, start=1):
        x1, y1, x2, y2 = face.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color=(0, 255, 128), thickness=2)
        label = f"Face {idx}: {face.confidence:.2f}"
        text_y = y1 - 8 if y1 > 20 else min(annotated.shape[0] - 8, y2 + 18)
        cv2.putText(
            annotated,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 128),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _find_default_image(samples_dir: Path) -> Path:
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        matches = sorted(samples_dir.glob(ext))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No sample image found in {samples_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect and crop faces from a single image.")
    parser.add_argument("--image", type=Path, default=None, help="Path to an input image.")
    parser.add_argument("--min-conf", type=float, default=0.5, help="Minimum face confidence.")
    parser.add_argument("--margin", type=float, default=0.2, help="Padding fraction around box.")
    args = parser.parse_args()

    image_path = args.image if args.image is not None else _find_default_image(Path("data/samples"))
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not decode image: {image_path}")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    faces_dir = Path("outputs/faces")
    visuals_dir = Path("outputs/visuals")
    faces_dir.mkdir(parents=True, exist_ok=True)
    visuals_dir.mkdir(parents=True, exist_ok=True)

    with FaceDetectorPipeline(
        min_detection_confidence=args.min_conf,
        crop_margin=args.margin,
    ) as detector:
        faces = detector.detect_faces(image_rgb)

    print(f"Input image:    {image_path} ({image_rgb.shape[1]}x{image_rgb.shape[0]})")
    print(f"Faces detected: {len(faces)}")

    if not faces:
        print("No faces detected. Try lowering --min-conf (e.g., 0.3) or using a clearer photo.")
        return

    annotated_rgb = draw_detections(image_rgb, faces)
    annotated_path = visuals_dir / f"{image_path.stem.strip()}_annotated.jpg"
    cv2.imwrite(str(annotated_path), cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR))

    for idx, face in enumerate(faces, start=1):
        crop_path = faces_dir / f"{image_path.stem.strip()}_face_{idx}.jpg"
        cv2.imwrite(str(crop_path), cv2.cvtColor(face.crop_rgb, cv2.COLOR_RGB2BGR))
        print(
            f"  Face {idx}: bbox={face.bbox}, confidence={face.confidence:.3f}, "
            f"crop_shape={face.crop_rgb.shape}, saved={crop_path}"
        )
    print(f"Annotated view: {annotated_path}")


if __name__ == "__main__":
    main()