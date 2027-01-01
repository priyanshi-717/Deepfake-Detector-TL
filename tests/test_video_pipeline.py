from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.classifier import ClassificationResult, InferenceError
from src.preprocessing.face_detector import FaceDetection, FaceDetectionError
from src.preprocessing.video_processor import MAX_SAMPLE_COUNT, VideoProcessingError
from src.video_aggregation import PeakFakeScore, VideoSummary
from src.video_pipeline import MAX_FACES_PER_FRAME, VideoDetectionPipeline


LEFT = FaceDetection((1, 1, 4, 4), 0.95)
RIGHT = FaceDetection((20, 1, 24, 4), 0.90)
LOW = ClassificationResult(real_score=0.875, fake_score=0.125)
MID = ClassificationResult(real_score=0.625, fake_score=0.375)
HIGH = ClassificationResult(real_score=0.125, fake_score=0.875)


def write_video(path, frame_count, codec="MJPG"):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 10.0, (32, 24))
    try:
        if not writer.isOpened():
            pytest.skip(f"Local OpenCV backend cannot encode {codec} fixtures")
        for index in range(frame_count):
            frame = np.empty((24, 32, 3), dtype=np.uint8)
            frame[:, :16] = (10, 20, 140 + index)
            frame[:, 16:] = (220, 30, 10)
            writer.write(frame)
    finally:
        writer.release()
    return path


@pytest.fixture
def video(tmp_path):
    return write_video(tmp_path / "synthetic.avi", 5)


@pytest.fixture
def models():
    detector = Mock(spec=["detect"])
    detector.detect.return_value = (LEFT,)
    classifier = Mock(spec=["classify"])
    classifier.classify.return_value = LOW
    return detector, classifier


def test_scores_are_paired_and_averaged_over_classified_frames(video, models):
    detector, classifier = models
    detector.detect.side_effect = [(LEFT,), (), (LEFT, RIGHT)]
    classifier.classify.side_effect = [MID, LOW, HIGH]

    result = VideoDetectionPipeline(*models).process(str(video), num_frames=3)

    assert result.metadata.actual_sampled_frame_count == 3
    assert [frame.frame_index for frame in result.frames] == [0, 2, 4]
    assert [frame.timestamp_seconds for frame in result.frames] == [0.0, 0.2, 0.4]
    first, empty, last = result.frames
    assert first.scores == MID
    assert empty.faces == ()
    assert empty.scores is None
    assert last.scores == HIGH
    assert [face.detection for face in last.faces] == [LEFT, RIGHT]
    assert [face.crop_box for face in last.faces] == [(0, 0, 5, 5), (19, 0, 25, 5)]
    assert [face.scores for face in last.faces] == [LOW, HIGH]

    first_crop, left_crop, right_crop = [call.args[0] for call in classifier.classify.call_args_list]
    assert first_crop.shape == left_crop.shape == (5, 5, 3)
    assert right_crop.shape == (5, 6, 3)
    assert left_crop[0, 0] == pytest.approx([144, 20, 10], abs=12)
    assert right_crop[0, 0] == pytest.approx([10, 30, 220], abs=12)
    assert not np.shares_memory(left_crop, detector.detect.call_args.args[0])
    assert result.summary == VideoSummary(
        sampled_frames=3,
        classified_frames=2,
        no_face_frames=1,
        classified_faces=3,
        detection_coverage=2 / 3,
        scores=ClassificationResult(real_score=0.375, fake_score=0.625),
        peak=PeakFakeScore(0.875, 4, 0.4),
    )


def test_mp4_no_face_video_has_coverage_but_no_prediction(tmp_path, models):
    video = write_video(tmp_path / "synthetic.mp4", 5, codec="mp4v")
    detector, classifier = models
    detector.detect.return_value = ()

    result = VideoDetectionPipeline(*models).process(video)

    assert all(frame.faces == () and frame.scores is None for frame in result.frames)
    assert result.summary == VideoSummary(5, 0, 5, 0, 0.0, None, None)
    classifier.classify.assert_not_called()


def test_ties_keep_first_detection_and_earliest_frame(video, models):
    detector, classifier = models
    detector.detect.side_effect = [(), (RIGHT, LEFT), (LEFT,)]
    tied = ClassificationResult(real_score=HIGH.real_score + 0.0000005, fake_score=HIGH.fake_score)
    classifier.classify.side_effect = [tied, HIGH, HIGH]

    result = VideoDetectionPipeline(*models).process(video, 3)

    assert result.frames[1].scores == tied
    assert result.summary.peak == PeakFakeScore(HIGH.fake_score, 2, 0.2)


@pytest.mark.parametrize(
    "invalid",
    [
        ClassificationResult(0.0, float("nan")),
        ClassificationResult(float("inf"), 0.0),
        ClassificationResult(2.0, -1.0),
        ClassificationResult(0.7, 0.7),
        ClassificationResult(True, 0.0),
        ClassificationResult("0.5", 0.5),
        None,
    ],
)
def test_invalid_classifier_output_fails_even_for_a_nonwinning_face(video, models, invalid):
    detector, classifier = models
    detector.detect.return_value = (LEFT, RIGHT)
    classifier.classify.side_effect = [HIGH, invalid]
    with pytest.raises(InferenceError, match="Classifier must return"):
        VideoDetectionPipeline(*models).process(video)
    assert detector.detect.call_count == 1
    assert classifier.classify.call_count == 2


def test_classifier_failure_after_success_aborts_and_pipeline_can_be_reused(video, models):
    detector, classifier = models
    failure = InferenceError("second frame failed")
    classifier.classify.side_effect = [LOW, failure]
    pipeline = VideoDetectionPipeline(*models)
    with pytest.raises(InferenceError) as caught:
        pipeline.process(video)
    assert caught.value is failure
    assert detector.detect.call_count == classifier.classify.call_count == 2

    classifier.classify.side_effect = None
    result = pipeline.process(video, 1)
    assert detector.detect.call_count == classifier.classify.call_count == 3
    assert result.summary.peak == PeakFakeScore(LOW.fake_score, 2, 0.2)


def test_detector_failure_propagates(video, models):
    detector, classifier = models
    failure = FaceDetectionError("detector failed")
    detector.detect.side_effect = failure
    with pytest.raises(FaceDetectionError) as caught:
        VideoDetectionPipeline(*models).process(video)
    assert caught.value is failure
    classifier.classify.assert_not_called()


@pytest.mark.parametrize("box", [(40, 1, 45, 4), (10, 1, 10, 2)])
def test_uncroppable_detection_fails_before_classifying_frame(video, models, box):
    detector, classifier = models
    detector.detect.return_value = (LEFT, FaceDetection(box, 0.9))
    with pytest.raises(FaceDetectionError, match="frame 0"):
        VideoDetectionPipeline(*models).process(video)
    classifier.classify.assert_not_called()


def test_input_failures_happen_before_inference(video, tmp_path, models):
    pipeline = VideoDetectionPipeline(*models)
    with pytest.raises(FileNotFoundError):
        pipeline.process(tmp_path / "missing.avi")
    with pytest.raises(TypeError, match="filesystem path"):
        pipeline.process(b"encoded bytes")
    with pytest.raises(ValueError, match="num_frames"):
        pipeline.process(video, MAX_SAMPLE_COUNT + 1)
    bad_video = tmp_path / "bad.avi"
    bad_video.write_bytes(b"not a video")
    with pytest.raises(VideoProcessingError, match="signature"):
        pipeline.process(bad_video)
    detector, classifier = models
    detector.detect.assert_not_called()
    classifier.classify.assert_not_called()


def test_pipeline_enforces_face_budget_and_reuses_models_at_limit(tmp_path, models):
    video = write_video(tmp_path / "budget.avi", MAX_SAMPLE_COUNT)
    detector, classifier = models
    detections = tuple(FaceDetection((x, 1, x + 2, 4), 0.9) for x in range(MAX_FACES_PER_FRAME))
    detector.detect.return_value = detections
    pipeline = VideoDetectionPipeline(*models)

    result = pipeline.process(video, MAX_SAMPLE_COUNT)
    assert detector.detect.call_count == MAX_SAMPLE_COUNT
    assert classifier.classify.call_count == MAX_SAMPLE_COUNT * MAX_FACES_PER_FRAME == 320
    assert result.summary.classified_faces == 320
    assert result.summary.detection_coverage == 1.0

    detector.detect.return_value += (RIGHT,)
    with pytest.raises(FaceDetectionError, match="inference limit"):
        pipeline.process(video, 1)
    assert classifier.classify.call_count == 320
