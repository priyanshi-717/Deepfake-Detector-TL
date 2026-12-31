import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image


import cv2
from pathlib import Path

video_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.mp4"

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

fps = cap.get(cv2.CAP_PROP_FPS)

delay = max(1, round(1000 / fps)) if fps > 0 else 33

frame_count = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    frame_count += 1

    show_image("Video Playback", frame)

    if cv2.waitKey(delay) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Total frames processed:", frame_count)
