from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.classifier import ArtifactError, ClassificationResult, InferenceError, ModelLoadError
from src.image_pipeline import ImageDetectionPipeline
from src.preprocessing import MAX_INPUT_BYTES, FaceDetection, FaceDetectionError, ImageProcessingError


@pytest.fixture
def image():
    rgb = np.zeros((8, 12, 3), dtype=np.uint8)
    rgb[:, :6] = [220, 60, 15]
    rgb[:, 6:] = [20, 75, 230]
    success, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert success
    return rgb, png.tobytes()


@pytest.fixture
def dependencies():
    detector = Mock(spec=["detect"])
    detector.detect.return_value = (FaceDetection((1, 1, 4, 4), 0.95),)
    classifier = Mock(spec=["classify"])
    classifier.classify.return_value = ClassificationResult(real_score=0.8, fake_score=0.2)
    return detector, classifier


def test_single_face_preserves_rgb_crop_metadata_and_named_scores(image, dependencies, tmp_path):
    rgb, png = image
    path = tmp_path / "image.png"
    path.write_bytes(png)
    detector, classifier = dependencies

    result = ImageDetectionPipeline(detector, classifier).process(path)

    (face,) = result.faces
    np.testing.assert_array_equal(result.image, rgb)
    assert detector.detect.call_args.args[0] is result.image
    assert face.crop.detection is detector.detect.return_value[0]
    assert face.crop.crop_box == (0, 0, 5, 5)
    np.testing.assert_array_equal(face.crop.image, rgb[:5, :5])
    assert not np.shares_memory(face.crop.image, result.image)
    assert classifier.classify.call_args.args[0] is face.crop.image
    assert face.scores.real_score == 0.8
    assert face.scores.fake_score == 0.2


def test_multiple_faces_preserve_detector_order_and_score_association(image, dependencies):
    _, png = image
    detector, classifier = dependencies
    right = FaceDetection((8, 1, 11, 4), 0.95)
    left = FaceDetection((1, 1, 4, 4), 0.90)
    detector.detect.return_value = (right, left)

    def score_crop(crop):
        if tuple(crop[0, 0]) == (20, 75, 230):
            return ClassificationResult(real_score=0.1, fake_score=0.9)
        assert tuple(crop[0, 0]) == (220, 60, 15)
        return ClassificationResult(real_score=0.7, fake_score=0.3)

    classifier.classify.side_effect = score_crop
    result = ImageDetectionPipeline(detector, classifier).process(memoryview(png))

    assert [face.crop.detection for face in result.faces] == [right, left]
    assert [(face.scores.real_score, face.scores.fake_score) for face in result.faces] == [
        (0.1, 0.9),
        (0.7, 0.3),
    ]
    assert classifier.classify.call_count == 2


def test_no_face_skips_classification(image, dependencies):
    rgb, png = image
    detector, classifier = dependencies
    detector.detect.return_value = ()

    result = ImageDetectionPipeline(detector, classifier).process(png)

    assert result.faces == ()
    np.testing.assert_array_equal(result.image, rgb)
    classifier.classify.assert_not_called()


@pytest.mark.parametrize(
    ("source", "error", "message"),
    [
        (b"not an image", ImageProcessingError, "Unsupported"),
        (b"", ImageProcessingError, "empty"),
        (42, TypeError, "encoded image"),
    ],
)
def test_invalid_input_stops_before_detection(dependencies, source, error, message):
    detector, classifier = dependencies

    with pytest.raises(error, match=message):
        ImageDetectionPipeline(detector, classifier).process(source)

    detector.detect.assert_not_called()
    classifier.classify.assert_not_called()


def test_oversized_input_stops_before_detection(dependencies):
    detector, classifier = dependencies
    with pytest.raises(ImageProcessingError, match="input limit"):
        ImageDetectionPipeline(detector, classifier).process(bytearray(MAX_INPUT_BYTES + 1))
    detector.detect.assert_not_called()
    classifier.classify.assert_not_called()


@pytest.mark.parametrize("error", [FaceDetectionError, FileNotFoundError])
def test_detector_failure_is_visible(image, dependencies, error):
    _, png = image
    detector, classifier = dependencies
    detector.detect.side_effect = error("detector unavailable")

    with pytest.raises(error, match="detector unavailable"):
        ImageDetectionPipeline(detector, classifier).process(png)

    classifier.classify.assert_not_called()


@pytest.mark.parametrize("box", [(15, 1, 18, 4), (8, 4, 8, 5)])
def test_uncroppable_detection_fails_the_whole_image(image, dependencies, box):
    _, png = image
    detector, classifier = dependencies
    detector.detect.return_value += (FaceDetection(box, 0.9),)

    with pytest.raises(FaceDetectionError, match="crop|outside"):
        ImageDetectionPipeline(detector, classifier).process(png)

    classifier.classify.assert_not_called()


@pytest.mark.parametrize("error", [ArtifactError, ModelLoadError, InferenceError])
def test_second_face_failure_does_not_return_partial_scores(image, dependencies, error):
    _, png = image
    detector, classifier = dependencies
    detector.detect.return_value += (FaceDetection((8, 1, 11, 4), 0.9),)
    failure = error("classification failed")
    classifier.classify.side_effect = [classifier.classify.return_value, failure]

    with pytest.raises(error) as caught:
        ImageDetectionPipeline(detector, classifier).process(png)

    assert caught.value is failure
    assert classifier.classify.call_count == 2


def test_reuses_injected_detector_and_classifier_across_images(image, dependencies):
    _, png = image
    detector, classifier = dependencies
    pipeline = ImageDetectionPipeline(detector, classifier)

    first = pipeline.process(png)
    second = pipeline.process(bytearray(png))

    assert detector.detect.call_count == classifier.classify.call_count == 2
    assert first.faces[0].scores == second.faces[0].scores
    assert first.image is not second.image
