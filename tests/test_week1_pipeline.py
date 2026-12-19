"""Unit tests for the Week 1 CV & preprocessing pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch

from src.face_detector import BoundingBox, bgr_to_rgb
from src.frame_sampler import load_image, load_media_frames, sample_video_frames
from src.pipeline import (
    extract_faces_from_media,
    save_face_crops,
    save_preview_grid,
)
from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    crop_face,
    expand_and_clamp_box,
    face_to_tensor,
    faces_to_batch_tensor,
    resize_face,
)


class _StubDetector:
    """Deterministic detector returning pre-configured boxes per frame call."""

    def __init__(self, responses: list[list[BoundingBox]]) -> None:
        self._responses = responses
        self._idx = 0

    def detect_rgb(self, rgb_frame: np.ndarray) -> list[BoundingBox]:
        if self._idx >= len(self._responses):
            return []
        boxes = self._responses[self._idx]
        self._idx += 1
        return boxes

    def close(self) -> None:
        pass


class Week1PipelineTests(unittest.TestCase):
    def _create_synthetic_video(
        self,
        path: Path,
        num_frames: int = 30,
        fps: float = 10.0,
        size: tuple[int, int] = (160, 120),
    ) -> None:
        width, height = size
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
        self.assertTrue(writer.isOpened(), "Failed to create synthetic test video")
        try:
            for i in range(num_frames):
                frame = np.full((height, width, 3), fill_value=i * 8 % 256, dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()

    def test_load_image_and_bgr_to_rgb(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "test.png"
            # Pure red in BGR is (0, 0, 255).
            bgr = np.zeros((40, 60, 3), dtype=np.uint8)
            bgr[:, :, 2] = 255
            cv2.imwrite(str(img_path), bgr)

            sampled = load_image(img_path)
            self.assertEqual(sampled.frame_index, 0)
            self.assertEqual(sampled.timestamp_sec, 0.0)
            rgb = bgr_to_rgb(sampled.bgr_frame)
            self.assertEqual(tuple(rgb[0, 0]), (255, 0, 0))
            self.assertTrue(rgb.flags["C_CONTIGUOUS"])

    def test_sample_video_frames_rate_and_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            video_path = Path(tmp) / "sample.mp4"
            self._create_synthetic_video(video_path, num_frames=30, fps=10.0)

            frames = sample_video_frames(video_path, sample_fps=1.0)
            self.assertEqual([f.frame_index for f in frames], [0, 10, 20])
            self.assertAlmostEqual(frames[1].timestamp_sec, 1.0, places=3)

            capped = sample_video_frames(video_path, sample_fps=2.0, max_frames=3)
            self.assertEqual(len(capped), 3)
            self.assertEqual([f.frame_index for f in capped], [0, 5, 10])

    def test_load_media_rejects_unsupported_extension(self) -> None:
        with self.assertRaises(ValueError):
            load_media_frames("notes.txt")

    def test_expand_and_clamp_box_padding_and_edges(self) -> None:
        center = BoundingBox(x=100, y=100, width=100, height=100, confidence=0.95)
        self.assertEqual(
            expand_and_clamp_box(center, frame_width=400, frame_height=400, padding_ratio=0.20),
            (80, 80, 220, 220),
        )

        corner = BoundingBox(x=5, y=5, width=100, height=100, confidence=0.9)
        x1, y1, x2, y2 = expand_and_clamp_box(
            corner, frame_width=110, frame_height=110, padding_ratio=0.20
        )
        self.assertEqual((x1, y1, x2, y2), (0, 0, 110, 110))

    def test_crop_resize_and_tensor_normalization(self) -> None:
        rgb = np.full((300, 300, 3), fill_value=128, dtype=np.uint8)
        box = BoundingBox(x=50, y=50, width=100, height=100, confidence=0.99)
        crop, coords = crop_face(rgb, box, padding_ratio=0.20)
        self.assertEqual(coords, (30, 30, 170, 170))
        self.assertEqual(crop.shape, (140, 140, 3))

        resized = resize_face(crop, target_size=(224, 224))
        self.assertEqual(resized.shape, (224, 224, 3))

        tensor = face_to_tensor(resized)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

        for c in range(3):
            expected = (128.0 / 255.0 - IMAGENET_MEAN[c]) / IMAGENET_STD[c]
            self.assertAlmostEqual(float(tensor[c, 0, 0].item()), expected, places=5)

    def test_faces_to_batch_tensor_empty_and_non_empty(self) -> None:
        empty = faces_to_batch_tensor([])
        self.assertEqual(tuple(empty.shape), (0, 3, 224, 224))
        self.assertEqual(empty.dtype, torch.float32)

        face_a = np.zeros((100, 100, 3), dtype=np.uint8)
        face_b = np.full((250, 200, 3), fill_value=255, dtype=np.uint8)
        batch = faces_to_batch_tensor([face_a, face_b])
        self.assertEqual(tuple(batch.shape), (2, 3, 224, 224))

    def test_pipeline_skips_zero_face_and_handles_multi_face_frames(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            video_path = tmp_dir / "multi.mp4"
            self._create_synthetic_video(
                video_path, num_frames=30, fps=10.0, size=(320, 240)
            )

            stub = _StubDetector(
                responses=[
                    [],  # frame 0: no face -> skipped
                    [
                        BoundingBox(x=20, y=20, width=80, height=80, confidence=0.92),
                        BoundingBox(x=180, y=40, width=90, height=90, confidence=0.81),
                    ],  # frame 10: 2 faces
                    [
                        BoundingBox(x=100, y=50, width=100, height=100, confidence=0.88),
                    ],  # frame 20: 1 face
                ]
            )

            result = extract_faces_from_media(
                media_path=video_path,
                sample_fps=1.0,
                padding_ratio=0.15,
                detector=stub,
            )

            self.assertEqual(result.total_frames_sampled, 3)
            self.assertEqual(result.skipped_frames_no_face, 1)
            self.assertEqual(len(result.faces), 3)
            self.assertEqual(tuple(result.tensor_batch.shape), (3, 3, 224, 224))

            crops = save_face_crops(result, tmp_dir / "crops")
            self.assertEqual(len(crops), 3)
            for crop_path in crops:
                self.assertTrue(crop_path.is_file())

            grid = save_preview_grid(result, tmp_dir / "grid.png")
            self.assertIsNotNone(grid)
            self.assertTrue(grid.is_file())


if __name__ == "__main__":
    unittest.main()
