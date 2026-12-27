import sys
from pathlib import Path
import cv2

video = Path(sys.argv[1] if len(sys.argv) > 1 else "data/vd1.mp4")
out = Path("frames") / video.stem
out.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise SystemExit("Could not open video")

interval = round(cap.get(cv2.CAP_PROP_FPS)) or 30   # about 1 frame per second
count = saved = 0
first = None

while True:
    ok, frame = cap.read()
    if not ok:                                      # end of video
        break
    if count % interval == 0:
        cv2.imwrite(str(out / f"frame_{count:05d}.jpg"), frame)
        if first is None:
            first = frame                           # remember it to show later
        saved += 1
    count += 1

cap.release()
print(f"FPS step: {interval}, read {count} frames, saved {saved}")

if first is not None:                               # show one selected frame
    cv2.imshow("first saved frame", first)
    cv2.waitKey(0)
    cv2.destroyAllWindows()