import sys
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from classifier import DeepfakeClassifier


def downscale(img):                      # lose resolution, then enlarge again
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 3, h // 3))
    return cv2.resize(small, (w, h))


def blur(img):
    return cv2.GaussianBlur(img, (9, 9), 0)


def jpeg_low(img):                       # heavy compression, like video frames
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 20])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


variants = {"original": lambda x: x, "downscaled": downscale,
            "blurred": blur, "jpeg quality 20": jpeg_low}

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "test" / "real"
images = [cv2.imread(str(p)) for p in sorted(folder.glob("*.jpg"))]
clf = DeepfakeClassifier()

for name, fn in variants.items():
    n_fake = sum(clf.predict(fn(img))["label"] == "Fake" for img in images)
    print(f"RESULT {name}: {n_fake}/{len(images)} real images predicted Fake")