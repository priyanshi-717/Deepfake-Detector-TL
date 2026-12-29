import cv2

# MediaPipe's old "solutions" API only exists in some versions (we pin 0.10.21).
# If it is missing, fall back to OpenCV's Haar cascade detector.
try:
    import mediapipe as mp
    _mp_fd = mp.solutions.face_detection
    USE_MEDIAPIPE = True
except (ImportError, AttributeError):
    USE_MEDIAPIPE = False


class FaceCropper:
    """Detect faces in a frame and return them as cropped images."""

    def __init__(self, margin=0.2, min_conf=0.5):
        self.margin = margin        # extra context around the face (0.2 = 20% of box size)
        self.min_conf = min_conf    # faces scoring below this are dropped
        if USE_MEDIAPIPE:
            self.detector = _mp_fd.FaceDetection(
                model_selection=1, min_detection_confidence=min_conf
            )
        else:
            path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.detector = cv2.CascadeClassifier(path)
        print("Detector:", "MediaPipe" if USE_MEDIAPIPE else "OpenCV Haar (fallback)")

    def _boxes(self, frame):
        """Return face boxes as (x, y, w, h) in pixels, sorted left to right."""
        h, w = frame.shape[:2]
        boxes = []
        if USE_MEDIAPIPE:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)   # MediaPipe needs RGB
            result = self.detector.process(rgb)
            for det in result.detections or []:
                # MediaPipe's own threshold doesn't filter the reported score,
                # so we filter on it ourselves.
                if det.score[0] < self.min_conf:
                    continue
                bb = det.location_data.relative_bounding_box
                boxes.append((int(bb.xmin * w), int(bb.ymin * h),
                              int(bb.width * w), int(bb.height * h)))
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for (x, y, bw, bh) in self.detector.detectMultiScale(
                    gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60)):
                boxes.append((int(x), int(y), int(bw), int(bh)))
        boxes.sort(key=lambda b: b[0])   # left to right, so face0 is the leftmost person
        return boxes

    def crop(self, frame):
        """Return a list of cropped face images (BGR) from one frame."""
        h, w = frame.shape[:2]
        crops = []
        for x, y, bw, bh in self._boxes(frame):
            mx, my = int(bw * self.margin), int(bh * self.margin)
            x1, y1 = max(x - mx, 0), max(y - my, 0)
            x2, y2 = min(x + bw + mx, w), min(y + bh + my, h)
            if x2 > x1 and y2 > y1:
                crops.append(frame[y1:y2, x1:x2])
        return crops


if __name__ == "__main__":
    img = cv2.imread("data/sample.jpg")
    if img is None:
        raise FileNotFoundError("data/sample.jpg not found. Run from the project root.")
    faces = FaceCropper().crop(img)
    print(f"Found {len(faces)} face(s)")
    for i, f in enumerate(faces):
        cv2.imwrite(f"data/faces/test_face{i}.jpg", f)