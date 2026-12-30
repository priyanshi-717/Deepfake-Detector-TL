"""End-to-end image deepfake detection pipeline.

Pipeline stages:
    Input Image -> Face Detection -> Face Cropping -> Preprocessing
                -> Deepfake Classification -> Prediction & Confidence Scores

Handles:
  - Single-face images
  - Multi-face images (scores every detected face)
  - No-face images (reports no face detected; optional full-frame fallback)
  - Invalid / corrupted image inputs
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from src.detect_faces import (
    DetectedFace,
    FaceDetectorWrapper,
    draw_face_boxes,
)
from src.detector import DEFAULT_MODEL_ID, DeepfakeDetector, PredictionResult

# BGR colors for OpenCV annotation
COLOR_REAL_BGR = (60, 175, 65)
COLOR_FAKE_BGR = (45, 55, 225)


@dataclass
class FaceClassificationResult:
    """Detection + classification result for a single face (or full-frame fallback)."""

    index: int
    bbox: Tuple[int, int, int, int]
    detection_confidence: float
    crop_rgb: np.ndarray
    prediction: PredictionResult
    is_full_frame: bool = False


@dataclass
class ImageDetectionResult:
    """Full pipeline result returned for an input image."""

    input_image_rgb: np.ndarray
    annotated_image_rgb: np.ndarray
    faces: List[FaceClassificationResult]
    face_detected: bool
    used_full_frame_fallback: bool
    detector_backend: str
    model_id: str
    overall_label: Optional[str]
    overall_real_score: Optional[float]
    overall_fake_score: Optional[float]
    message: str


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Load an image file safely into a BGR numpy array."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not decode image file: {path}")
    return img


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR uint8 numpy array."""
    rgb = np.array(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class DeepfakeImagePipeline:
    """Reusable pipeline combining face detection and ViT deepfake classification."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        face_backend: str = "mediapipe",
        min_detection_confidence: float = 0.5,
        detector: Optional[DeepfakeDetector] = None,
    ) -> None:
        self.model_id = model_id
        self.face_backend = face_backend
        self.min_detection_confidence = min_detection_confidence
        self.detector = detector if detector is not None else DeepfakeDetector(model_id=model_id)

    def analyze_bgr(
        self,
        image_bgr: np.ndarray,
        padding_ratio: float = 0.2,
        fallback_to_full_frame: bool = False,
        min_detection_confidence: Optional[float] = None,
    ) -> ImageDetectionResult:
        """Run the full pipeline on a BGR image array."""
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise ValueError("Invalid or empty image provided.")

        conf = (
            self.min_detection_confidence
            if min_detection_confidence is None
            else min_detection_confidence
        )
        input_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        with FaceDetectorWrapper(
            backend=self.face_backend, min_confidence=conf
        ) as face_detector:
            detected_faces: List[DetectedFace] = face_detector.detect(
                image_bgr, padding_ratio=padding_ratio
            )
            active_backend = face_detector.active_backend

        # Case 1: No face detected
        if not detected_faces:
            if not fallback_to_full_frame:
                return ImageDetectionResult(
                    input_image_rgb=input_rgb,
                    annotated_image_rgb=input_rgb.copy(),
                    faces=[],
                    face_detected=False,
                    used_full_frame_fallback=False,
                    detector_backend=active_backend,
                    model_id=self.model_id,
                    overall_label=None,
                    overall_real_score=None,
                    overall_fake_score=None,
                    message=(
                        "No face detected in the image. Enable 'Full-frame fallback' in the "
                        "sidebar to classify the entire image anyway."
                    ),
                )

            pred = self.detector.predict(input_rgb)
            h, w = image_bgr.shape[:2]
            full_result = FaceClassificationResult(
                index=1,
                bbox=(0, 0, w, h),
                detection_confidence=0.0,
                crop_rgb=input_rgb.copy(),
                prediction=pred,
                is_full_frame=True,
            )
            return ImageDetectionResult(
                input_image_rgb=input_rgb,
                annotated_image_rgb=input_rgb.copy(),
                faces=[full_result],
                face_detected=False,
                used_full_frame_fallback=True,
                detector_backend=active_backend,
                model_id=self.model_id,
                overall_label=pred.label,
                overall_real_score=pred.real_score,
                overall_fake_score=pred.fake_score,
                message=(
                    "No face detected; classified the full frame instead as a fallback."
                ),
            )

        # Case 2: One or more faces detected
        crops_rgb = [cv2.cvtColor(f.crop_bgr, cv2.COLOR_BGR2RGB) for f in detected_faces]
        predictions = self.detector.predict_batch(crops_rgb)

        face_results: List[FaceClassificationResult] = []
        labels: List[str] = []
        colors: List[Tuple[int, int, int]] = []

        for idx, (det, crop_rgb, pred) in enumerate(
            zip(detected_faces, crops_rgb, predictions), start=1
        ):
            face_results.append(
                FaceClassificationResult(
                    index=idx,
                    bbox=det.bbox,
                    detection_confidence=det.confidence,
                    crop_rgb=crop_rgb,
                    prediction=pred,
                    is_full_frame=False,
                )
            )
            short_label = "Real" if pred.label == "Real" else "Fake"
            labels.append(f"#{idx} {short_label} ({pred.confidence:.0%})")
            colors.append(COLOR_REAL_BGR if pred.label == "Real" else COLOR_FAKE_BGR)

        annotated_bgr = draw_face_boxes(
            image_bgr, detected_faces, labels=labels, colors=colors
        )
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        # Conservative aggregate rule for multi-face images: report highest fake risk.
        worst_face = max(face_results, key=lambda r: r.prediction.fake_score)
        n = len(face_results)
        msg = (
            f"Detected {n} face{'s' if n > 1 else ''} using {active_backend}."
            + (
                " Showing per-face predictions; overall status reflects the highest AI-Manipulated score."
                if n > 1
                else ""
            )
        )

        return ImageDetectionResult(
            input_image_rgb=input_rgb,
            annotated_image_rgb=annotated_rgb,
            faces=face_results,
            face_detected=True,
            used_full_frame_fallback=False,
            detector_backend=active_backend,
            model_id=self.model_id,
            overall_label=worst_face.prediction.label,
            overall_real_score=worst_face.prediction.real_score,
            overall_fake_score=worst_face.prediction.fake_score,
            message=msg,
        )

    def analyze_path(
        self,
        image_path: str | Path,
        padding_ratio: float = 0.2,
        fallback_to_full_frame: bool = False,
        min_detection_confidence: Optional[float] = None,
    ) -> ImageDetectionResult:
        """Load an image from disk and run the full pipeline."""
        return self.analyze_bgr(
            load_image_bgr(image_path),
            padding_ratio=padding_ratio,
            fallback_to_full_frame=fallback_to_full_frame,
            min_detection_confidence=min_detection_confidence,
        )

    def analyze_pil(
        self,
        image: Image.Image,
        padding_ratio: float = 0.2,
        fallback_to_full_frame: bool = False,
        min_detection_confidence: Optional[float] = None,
    ) -> ImageDetectionResult:
        """Run the full pipeline on a PIL image."""
        return self.analyze_bgr(
            pil_to_bgr(image),
            padding_ratio=padding_ratio,
            fallback_to_full_frame=fallback_to_full_frame,
            min_detection_confidence=min_detection_confidence,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end face detection + deepfake classification on an image."
    )
    parser.add_argument("--image", type=str, default="data/sample.jpg")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--backend", type=str, default="mediapipe", choices=["mediapipe", "haar"])
    parser.add_argument("--min-confidence", type=float, default=0.5)
    parser.add_argument("--padding-ratio", type=float, default=0.2)
    parser.add_argument("--fallback-full-frame", action="store_true")
    parser.add_argument("--save-annotated", type=str, default=None)
    args = parser.parse_args()

    pipeline = DeepfakeImagePipeline(
        model_id=args.model_id,
        face_backend=args.backend,
        min_detection_confidence=args.min_confidence,
    )
    result = pipeline.analyze_path(
        args.image,
        padding_ratio=args.padding_ratio,
        fallback_to_full_frame=args.fallback_full_frame,
    )

    print(f"Image: {args.image}")
    print(f"Status: {result.message}")
    print(f"Model: {result.model_id} | Face backend: {result.detector_backend}")

    for face in result.faces:
        p = face.prediction
        tag = "Full frame" if face.is_full_frame else f"Face #{face.index}"
        print(
            f"  {tag} bbox={face.bbox} det_conf={face.detection_confidence:.2f} -> "
            f"{p.label} (Real={p.real_score:.2%}, AI-Manipulated={p.fake_score:.2%})"
        )

    if args.save_annotated:
        out_path = Path(args.save_annotated)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_bgr = cv2.cvtColor(result.annotated_image_rgb, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), annotated_bgr)
        print(f"Saved annotated output to {out_path}")


if __name__ == "__main__":
    main()
