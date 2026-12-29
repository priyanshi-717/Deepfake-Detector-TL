"""
Face extraction module for images and videos using OpenCV and MediaPipe Tasks.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image


class FaceExtractor:
    """Detects and crops faces from RGB images and short video files."""

    def __init__(self, min_confidence: float = 0.5) -> None:
        self.min_confidence = min_confidence

        model_path = hf_hub_download(
            repo_id="litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range",
            filename="blaze_face_short_range.tflite",
        )

        base_options = mp.tasks.BaseOptions(model_asset_path=model_path)
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            min_detection_confidence=self.min_confidence,
        )
        self.detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def extract_faces_from_image(
        self,
        image_rgb: np.ndarray,
        padding: float = 0.25,
    ) -> List[Dict]:
        if image_rgb is None or image_rgb.size == 0:
            return []

        height, width, _ = image_rgb.shape
        rgb_contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)

        detection_result = self.detector.detect(mp_image)
        if not detection_result.detections:
            return []

        faces: List[Dict] = []
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            score = float(detection.categories[0].score) if detection.categories else 0.0

            pad_x = int(bbox.width * padding)
            pad_y = int(bbox.height * padding)

            x1 = max(0, bbox.origin_x - pad_x)
            y1 = max(0, bbox.origin_y - pad_y)
            x2 = min(width, bbox.origin_x + bbox.width + pad_x)
            y2 = min(height, bbox.origin_y + bbox.height + pad_y)

            if x2 <= x1 or y2 <= y1:
                continue

            crop_array = rgb_contiguous[y1:y2, x1:x2]
            faces.append(
                {
                    "crop": Image.fromarray(crop_array),
                    "bbox": (x1, y1, x2, y2),
                    "confidence": round(score, 4),
                }
            )

        faces.sort(key=lambda item: item["confidence"], reverse=True)
        return faces

    @staticmethod
    def draw_boxes(image_rgb: np.ndarray, faces: List[Dict]) -> np.ndarray:
        """Draw green bounding boxes and confidence labels on a copy of an RGB image."""
        annotated = image_rgb.copy()
        min_dim = min(annotated.shape[:2]) if annotated.ndim >= 2 else 480
        thickness = max(2, min_dim // 180)
        font_scale = max(0.55, min(1.4, min_dim / 850.0))

        for idx, face in enumerate(faces, start=1):
            x1, y1, x2, y2 = map(int, face["bbox"])
            conf = float(face["confidence"])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 80), thickness)
            label = f"Face {idx}: {conf * 100:.1f}%"
            text_y = max(int(24 * font_scale), y1 - 8)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 220, 80),
                thickness,
                cv2.LINE_AA,
            )
        return annotated

    def extract_faces_from_video(
        self,
        video_path: str,
        max_frames: int = 12,
        padding: float = 0.25,
        max_duration_sec: Optional[float] = None,
        max_pixels: Optional[int] = None,
        max_faces_per_frame: Optional[int] = None,
    ) -> Tuple[List[Dict], Dict]:
        """Uniformly sample frames across a video and extract faces from each frame."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError("Unable to open video. Please upload a valid MP4, MOV, or AVI file.")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            raw_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            width = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if not all(math.isfinite(v) and v > 0 for v in (fps, raw_frames, width, height)):
                raise ValueError("Invalid or unsupported video metadata.")

            total_frames = int(raw_frames)
            duration_sec = round(total_frames / fps, 2)

            if max_duration_sec is not None and (total_frames / fps) > max_duration_sec:
                raise ValueError(
                    f"Video duration ({duration_sec:.1f}s) exceeds the {int(max_duration_sec)}-second limit."
                )
            if max_pixels is not None and (width * height) > max_pixels:
                raise ValueError("Video resolution exceeds the Full HD (1920×1080) limit.")

            num_samples = min(max_frames, total_frames)
            sample_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
            sample_indices = sorted(set(int(i) for i in sample_indices))

            frame_results: List[Dict] = []
            for frame_idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame_bgr = cap.read()
                if not success or frame_bgr is None:
                    continue

                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces = self.extract_faces_from_image(frame_rgb, padding=padding)
                if max_faces_per_frame is not None:
                    faces = faces[:max_faces_per_frame]

                frame_results.append(
                    {
                        "frame_index": frame_idx,
                        "timestamp_sec": round(frame_idx / fps, 2),
                        "faces": faces,
                    }
                )

            metadata = {
                "fps": round(fps, 2),
                "total_frames": total_frames,
                "duration_sec": duration_sec,
                "sampled_frames": len(frame_results),
            }
            return frame_results, metadata
        finally:
            cap.release()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        self.detector.close()