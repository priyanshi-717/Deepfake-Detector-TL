"""Records a 10-second sample video and one photo from the webcam.
Output: data/sample.mp4 and data/sample.jpg
"""
import time
import cv2

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("Cannot open webcam. Allow camera access for VS Code in System Settings > Privacy & Security > Camera.")

# Let the camera warm up
for _ in range(30):
    cap.read()

ok, frame = cap.read()
h, w = frame.shape[:2]
cv2.imwrite("data/sample.jpg", frame)

writer = cv2.VideoWriter("data/sample.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
print("Recording 10 seconds. Look at the camera and move your head a little...")
start = time.time()
while time.time() - start < 10:
    ok, frame = cap.read()
    if not ok:
        break
    writer.write(frame)

writer.release()
cap.release()
print("Saved data/sample.mp4 and data/sample.jpg")
