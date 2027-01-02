"""Quick self-check of the video logic, without the AI models: python src/test_video.py"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

import video
from video import FRAMES, analyse_frames, frame_count, sample_frames, video_verdict
from video_report import measure, with_face

band = (0.2, 0.8)
assert video_verdict([0.9, 0.9, 0.9], band)[0] == "AI-Manipulated"
assert video_verdict([0.1, 0.1, 0.1], band)[0] == "Real"
assert video_verdict([0.1, 0.9, 0.5], band)[0] == "Not sure"
assert video_verdict([0.1, 0.1, 0.1, 0.1, 0.9], band)[0] != "AI-Manipulated"   # one bad frame is not enough
assert video_verdict([], band)[:2] == ("Not sure", None)                       # no faces at all
assert video_verdict([0.9, 0.9], band)[0] == "Not sure"                        # too few frames

with tempfile.TemporaryDirectory() as folder:
    for length in (5, 100, 401):
        path = Path(folder) / f"{length}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        for _ in range(length):
            writer.write(np.zeros((48, 64, 3), np.uint8))
        writer.release()
        frames = sample_frames(path)
        assert min(length, FRAMES) * 0.7 <= len(frames) <= FRAMES, (length, len(frames))
        assert frames[-1][0] >= length / 25 * 0.75, "the end of the video is not covered"

    # A shorter copy gives the same moments as the video it was made from
    numbers = [round(25 * seconds) for seconds, _ in sample_frames(Path(folder) / "401.avi")]
    shorter = [round(25 * seconds) for seconds, _ in sample_frames(Path(folder) / "100.avi", same_as=Path(folder) / "401.avi")]
    assert shorter == [number for number in numbers if number < 100]

    # A video that does not store its length is counted, so a long one cannot fill the memory
    # (A wrapper, because Python can crash on a subclass of an OpenCV class.)
    class NoLength:
        def __init__(self, path):
            self.video = normal(path)

        def get(self, what):
            return 0 if what == cv2.CAP_PROP_FRAME_COUNT else self.video.get(what)

        def __getattr__(self, name):
            return getattr(self.video, name)
    normal, cv2.VideoCapture = cv2.VideoCapture, NoLength
    assert frame_count(Path(folder) / "401.avi") == 401 and len(sample_frames(Path(folder) / "401.avi")) <= FRAMES
    cv2.VideoCapture = normal

    broken = Path(folder) / "broken.mp4"
    broken.write_bytes(b"not a video")
    try:
        sample_frames(broken)
        raise AssertionError("a broken file was accepted")
    except ValueError:
        pass

# No clear face anywhere: the app says Not sure, and the report leaves the video out
class AnyModel:
    not_sure = band
video.analyse_image = lambda *_: {"faces": [], "boxed": None}
nothing = analyse_frames([(0, None), (1, None), (2, None)], None, AnyModel)
assert (nothing["label"], nothing["fake"], nothing["used"]) == ("Not sure", None, 0)
rows = [{"kind": "real", "video_model": [0.1]}, {"kind": "FaceSwap", "video_model": [0.9]}, {"kind": "real", "video_model": [None]}]
assert measure(with_face(rows), "video_model")["videos"] == 2
print("All video checks passed.")
