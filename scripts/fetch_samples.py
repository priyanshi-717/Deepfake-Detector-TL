import urllib.request
from pathlib import Path
import cv2
import numpy as np

out = Path("samples")
out.mkdir(exist_ok=True)

base = "https://github.com/intel-iot-devkit/sample-videos/raw/master"
clips = {
    "single_face.mp4": f"{base}/head-pose-face-detection-female.mp4",
    "group_faces.mp4": f"{base}/head-pose-face-detection-female-and-male.mp4",
    "no_face.mp4": f"{base}/car-detection.mp4",
}

for name, url in clips.items():
    dst = out / name
    print(f"Downloading {name}...")
    urllib.request.urlretrieve(url, dst)

# Safety check: keep normal clips under 55 s
for name in clips:
    p = out / name
    cap = cv2.VideoCapture(str(p))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if dur > 55:
        tmp = out / f"_tmp_{name}"
        w, h = int(cap.get(3)), int(cap.get(4))
        wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _ in range(int(fps * 30)):
            ok, frame = cap.read()
            if not ok:
                break
            wr.write(frame)
        wr.release()
        cap.release()
        tmp.replace(p)
        print(f"Trimmed {name} ({dur:.1f}s -> 30.0s)")
    else:
        cap.release()
        print(f"Ready: {name} ({dur:.1f}s)")

# 4) Face photo and 6) Tiny <64 px image from single_face.mp4
cap = cv2.VideoCapture(str(out / "single_face.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 30)
ok, frame = cap.read()
cap.release()
assert ok, "Failed to read frame from single_face.mp4"
cv2.imwrite(str(out / "face_photo.jpg"), frame)
cv2.imwrite(str(out / "too_small.jpg"), cv2.resize(frame, (48, 48)))

# 5) 65-second lightweight video to trigger too_long
wr = cv2.VideoWriter(str(out / "too_long.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (320, 240))
blank = np.full((240, 320, 3), 120, dtype=np.uint8)
for _ in range(5 * 65):
    wr.write(blank)
wr.release()

print("Done: all 6 samples created in samples\\")
