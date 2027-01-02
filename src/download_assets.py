"""Download the face-detection model and the two sample videos (about 22 MB).

Run from the project root:
    python src/download_assets.py
"""
from pathlib import Path
from threading import Lock
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parent.parent
INTEL = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"

FILES = {
    "models/blaze_face_short_range.tflite":
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
    "data/samples/face-demographics-walking.mp4": INTEL + "face-demographics-walking.mp4",
    "data/samples/head-pose-face-detection-female.mp4":
        INTEL + "head-pose-face-detection-female.mp4",
}

one_at_a_time = Lock()                       # several workers may ask for the same file


def fetch(name):
    """Download one file, unless it is already there."""
    path = ROOT / name
    with one_at_a_time:
        if path.exists():
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        print("downloading  :", name)
        partial = path.with_suffix(".part")      # a broken download never looks complete
        urlretrieve(url=FILES[name], filename=partial)
        partial.replace(path)


if __name__ == "__main__":
    for name in FILES:
        fetch(name)
    print("Done.")
