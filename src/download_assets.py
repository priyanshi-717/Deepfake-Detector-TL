"""Download the face-detection model and the two sample videos (about 22 MB).

Run from the project root:
    python src/download_assets.py
"""
from pathlib import Path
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

for name, url in FILES.items():
    path = ROOT / name
    if path.exists():
        print("already there:", name)
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading  :", name)
    partial = path.with_suffix(".part")      # a broken download never looks complete
    urlretrieve(url, partial)
    partial.replace(path)
print("Done.")
