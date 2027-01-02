"""Quick self-check of the photo answers, without the AI models: python src/test_detector.py"""
import tempfile
from pathlib import Path

import detector
import download_assets
import face_pipeline
from detector import MIN_FACE, verdict


def answer(fake, size=200):
    return verdict({"real": 1 - fake, "fake": fake}, (0, 0, size, size), (0.2, 0.8))[0]


assert answer(0.1) == "Real"
assert answer(0.9) == "AI-Manipulated"
assert answer(0.8) == "AI-Manipulated" and answer(0.2) == "Not sure"      # exactly on the limits
assert answer(0.5) == "Not sure"
assert answer(0.99, MIN_FACE - 1) == "Not sure"                           # too small to judge
assert answer(0.99, MIN_FACE) == "AI-Manipulated"

# A fresh computer: the face model is downloaded, and without internet there is a clear message
with tempfile.TemporaryDirectory() as folder:
    for module in (download_assets, face_pipeline):
        module.ROOT = Path(folder)
    face_pipeline.MODEL_PATH = Path(folder) / "models" / "blaze_face_short_range.tflite"

    def no_internet(**_):
        raise OSError("no internet")
    normal, download_assets.urlretrieve = download_assets.urlretrieve, no_internet
    try:
        face_pipeline.load_detector()
        raise AssertionError("no error without internet")
    except FileNotFoundError:
        pass
    download_assets.urlretrieve = normal
    face_pipeline.load_detector().close()
    assert face_pipeline.MODEL_PATH.exists()

# No video model here and no internet: videos fall back to the photo model instead of crashing
def no_download(_):
    raise OSError("no internet")
detector.VIDEO_DIR, detector.snapshot_download = Path("missing"), no_download
assert detector.load_video_classifier("photo model") == "photo model"
print("All photo checks passed.")
