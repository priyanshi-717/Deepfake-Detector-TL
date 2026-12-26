"""
Face extraction module for images and videos using OpenCV and MediaPipe Tasks.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image


class FaceExtractor:
    """Detects and crops faces from RGB images and short video files."""

    def __init__(self, min_confidence: float = 0.5) -> None:
        """
        Initialize MediaPipe's BlazeFace detector (Tasks API).

        Args:
            min_confidence: Minimum detection score (0.0 to 1.0) to keep a face.
        """
        self.min_confidence = min_confidence

        # Auto-download the official 230 KB BlazeFace model into the local HF cache
        # (kept outside the Git repo so we never commit binary model files).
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
        """
        Detect all faces in a single RGB image and return padded crops.

        Args:
            image_rgb: NumPy array of shape (H, W, 3) in RGB order (uint8).
            padding: Extra margin around each face box (0.25 = 25% on each side)
                     so chin, forehead, and hairline artifacts stay visible.

        Returns:
            List of dictionaries, sorted by highest confidence first:
            [{"crop": PIL.Image, "bbox": (x1, y1, x2, y2), "confidence": float}]
        """
        if image_rgb is None or image_rgb.size == 0:
            return []

        height, width, _ = image_rgb.shape

        # MediaPipe requires a contiguous uint8 RGB array wrapped as an mp.Image
        rgb_contiguous = np.ascontiguousarray(image_rgb, dtype=np.uint8)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contiguous)

        detection_result = self.detector.detect(mp_image)
        if not detection_result.detections:
            return []

        faces: List[Dict] = []
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            score = float(detection.categories[0].score) if detection.categories else 0.0

            # Expand bounding box by `padding` while clamping to image boundaries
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

        # Put the most confident face detection first
        faces.sort(key=lambda item: item["confidence"], reverse=True)
        return faces

    @staticmethod
    def draw_boxes(image_rgb: np.ndarray, faces: List[Dict]) -> np.ndarray:
        """Draw green bounding boxes and confidence labels on a copy of an RGB image."""
        annotated = image_rgb.copy()
        for idx, face in enumerate(faces, start=1):
            x1, y1, x2, y2 = face["bbox"]
            conf = face["confidence"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"Face {idx}: {conf * 100:.1f}%"
            text_y = max(20, y1 - 10)
            cv2.putText(
                annotated,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )
        return annotated

    def extract_faces_from_video(
        self,
        video_path: str,
        max_frames: int = 16,
        padding: float = 0.25,
    ) -> Tuple[List[Dict], Dict]:
        """
        Uniformly sample frames across a video and extract faces from each frame.

        Args:
            video_path: Path to an MP4/AVI/MOV video file.
            max_frames: Maximum evenly spaced frames to analyze.
            padding: Extra margin around each detected face box.

        Returns:
            (frame_results, metadata)
            - frame_results: list of {"frame_index", "timestamp_sec", "faces"}
            - metadata: dict with fps, total_frames, duration_sec, sampled_frames
        """
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0

            # Pick evenly spaced frame numbers across the full video timeline
            if total_frames > 0:
                num_samples = min(max_frames, total_frames)
                sample_indices = np.linspace(0, total_frames - 1, num=num_samples, dtype=int)
                sample_indices = sorted(set(int(i) for i in sample_indices))
            else:
                sample_indices = list(range(max_frames))

            frame_results: List[Dict] = []
            for frame_idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                success, frame_bgr = cap.read()
                if not success or frame_bgr is None:
                    continue

                # Convert OpenCV BGR -> RGB before sending to MediaPipe
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                faces = self.extract_faces_from_image(frame_rgb, padding=padding)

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