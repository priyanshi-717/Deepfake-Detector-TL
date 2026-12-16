import cv2
import numpy as np
import pytest

from src.preprocessing import FaceDetection, crop_faces, extract_frame_faces, load_image, sample_video_frames


@pytest.fixture
def image():
    return np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)


def test_zero_margin_crop_owns_memory(image):
    detection = FaceDetection((2, 1, 5, 4), 0.9)
    (crop,) = crop_faces(image, [detection], margin=0)
    np.testing.assert_array_equal(crop.image, image[1:4, 2:5])
    assert crop.image.shape == (3, 3, 3)
    assert crop.image.dtype == np.uint8
    assert not np.shares_memory(crop.image, image)
    assert crop.detection is detection


def test_margin_multiple_faces_and_clipping(image):
    detections = [
        FaceDetection((-1, 0, 4, 4), 0.9),
        FaceDetection((7, 5, 8, 6), 0.88),
        FaceDetection((9, 8, 11, 10), 0.86),
    ]
    first, second = crop_faces(image, detections)
    assert first.crop_box == (0, 0, 5, 5)
    assert second.crop_box == (6, 4, 8, 6)
    np.testing.assert_array_equal(second.image, image[4:6, 6:8])
    assert crop_faces(image, []) == ()


@pytest.mark.parametrize("box", [(1, 2, 1, 3), (2, 5, 4, 3), (1.5, 1, 3, 3), (1, 2, 3)])
def test_invalid_boxes(image, box):
    with pytest.raises(ValueError):
        crop_faces(image, [FaceDetection(box, 0.9)])


@pytest.mark.parametrize("margin", [-0.1, 1.1, True, float("nan"), float("inf")])
def test_invalid_margin(image, margin):
    with pytest.raises(ValueError, match="margin"):
        crop_faces(image, [], margin=margin)


def test_phase_one_media_contract(tmp_path):
    class Detector:
        def detect(self, image):
            assert image.dtype == np.uint8 and image.shape == (48, 64, 3)
            assert int(image[0, 0, 0]) > int(image[0, 0, 2])
            return (FaceDetection((2, 3, 7, 8), 0.95),)

    bgr = np.full((48, 64, 3), [15, 70, 200], dtype=np.uint8)
    png = tmp_path / "image.png"
    assert cv2.imwrite(str(png), bgr)
    rgb = load_image(png)
    detector = Detector()
    (face,) = crop_faces(rgb, detector.detect(rgb), margin=0)
    np.testing.assert_array_equal(face.image[0, 0], [200, 70, 15])

    avi = tmp_path / "short.avi"
    writer = cv2.VideoWriter(str(avi), cv2.VideoWriter_fourcc(*"MJPG"), 5, (64, 48))
    try:
        if not writer.isOpened():
            pytest.skip("MJPEG encoder unavailable")
        for _ in range(4):
            writer.write(bgr)
    finally:
        writer.release()
    sample = sample_video_frames(avi, 2)
    results = tuple(extract_frame_faces(sample.frames, detector, margin=0))
    assert [(r.frame_index, r.timestamp_seconds) for r in results] == [(0, 0.0), (3, 0.6)]
    for result, frame in zip(results, sample.frames, strict=True):
        np.testing.assert_array_equal(result.faces[0].image, frame.image[3:8, 2:7])
