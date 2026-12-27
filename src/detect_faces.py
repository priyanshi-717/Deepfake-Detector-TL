import csv
import sys
import urllib.request
from pathlib import Path
import cv2
import mediapipe as mp

MARGIN = 0.20   # extra space around the face (0.20 = 20% on each side)

MODEL = Path("blaze_face_short_range.tflite")
URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
       "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")
if not MODEL.exists():                      # download the model once
    urllib.request.urlretrieve(URL, MODEL)

frames = Path(sys.argv[1] if len(sys.argv) > 1 else "frames/vd1")
paths = sorted(frames.glob("*.jpg"))
if not paths:
    raise SystemExit(f"No frames found in {frames}. Run extract_frames.py first.")

faces = Path("faces") / frames.name
boxes = Path("boxed") / frames.name
reports = Path("reports")
for folder in (faces, boxes, reports):
    folder.mkdir(parents=True, exist_ok=True)


def add_margin(box, img_w, img_h):
    """Make the face box bigger, but keep it inside the image."""
    mx = int(box.width * MARGIN)
    my = int(box.height * MARGIN)
    x1 = max(box.origin_x - mx, 0)
    y1 = max(box.origin_y - my, 0)
    x2 = min(box.origin_x + box.width + mx, img_w)
    y2 = min(box.origin_y + box.height + my, img_h)
    return x1, y1, x2, y2


def blur_score(image):
    """Higher number = sharper image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (224, 224))     # same size, so faces can be compared
    return cv2.Laplacian(gray, cv2.CV_64F).var()


options = mp.tasks.vision.FaceDetectorOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
    running_mode=mp.tasks.vision.RunningMode.IMAGE)

rows = []                # one row per face (or per frame with no face)
total_faces = 0
frames_without_face = 0

with mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
    for path in paths:
        frame = cv2.imread(str(path))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe needs RGB
        result = detector.detect(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

        found = len(result.detections)
        boxed = frame.copy()

        if found == 0:                                 # handle no face
            frames_without_face += 1
            rows.append([path.name, 0, "", "", "", "", ""])
            print("No face:", path.name)

        for i, det in enumerate(result.detections):
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = add_margin(det.bounding_box, w, h)
            face = frame[y1:y2, x1:x2]
            face_name = f"{path.stem}_face{i}.jpg"
            cv2.imwrite(str(faces / face_name), face)
            cv2.rectangle(boxed, (x1, y1), (x2, y2), (0, 255, 0),
                          max(2, w // 500))            # thicker line for big videos

            rows.append([path.name, found, face_name,
                         round(det.categories[0].score, 3),
                         round(blur_score(face), 1), x2 - x1, y2 - y1])
            total_faces += 1

        cv2.imwrite(str(boxes / path.name), boxed)

# ---- save the detection report ----
report = reports / f"{frames.name}_report.csv"
with open(report, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame", "faces_found", "face_file", "confidence",
                     "blur_score", "face_width", "face_height"])
    writer.writerows(rows)

scores = [r[3] for r in rows if r[1] > 0]
print("\n----- Detection Summary -----")
print("Frames checked     :", len(paths))
print("Frames with no face:", frames_without_face)
print("Faces saved        :", total_faces)
if scores:
    print("Average confidence :", round(sum(scores) / len(scores), 3))
print("Report saved to    :", report)