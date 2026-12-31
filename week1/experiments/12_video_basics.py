import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image

import cv2
from pathlib import Path

video_path = Path(__file__).resolve().parent.parent / "sample_inputs" / "sample.mp4"

# Open the video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("Could not open the video.")

# Retrieve video properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Video properties")
print("----------------")
print("Width:", width)
print("Height:", height)
print("Resolution:", width, "x", height)
print("FPS:", fps)
print("Total frames:", frame_count)

if fps > 0:
    duration = frame_count / fps
    print("Estimated duration:", round(duration, 2), "seconds")
else:
    print("Duration unavailable")

# Read the first frame
ret, frame = cap.read()

if ret:
    print("\nFirst frame properties")
    print("Shape:", frame.shape)
    print("Data type:", frame.dtype)

    show_image("First Frame", frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Could not read the first frame.")

# Release video resources
cap.release()
