import os
import cv2 as cv

FRAMES_DIR = "frames"
SAMPLE_IMAGE = "sample.jpg"
FACES_DIR = "faces"
OUTPUTS_DIR = "outputs"

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Load OpenCV's pre-trained frontal face detector
cascade_path = cv.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv.CascadeClassifier(cascade_path)

if face_cascade.empty():
    raise RuntimeError("Failed to load Haar Cascade classifier.")

# Build list of (img_path, display_name) to process
targets = []

if os.path.exists(SAMPLE_IMAGE):
    targets.append((SAMPLE_IMAGE, SAMPLE_IMAGE))

if os.path.exists(FRAMES_DIR):
    for f in sorted(os.listdir(FRAMES_DIR)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            targets.append((os.path.join(FRAMES_DIR, f), f))

if not targets:
    print("No images found (neither sample.jpg nor frames/).")
    exit()

total_faces = 0

for img_path, filename in targets:
    frame = cv.imread(img_path)

    if frame is None:
        print(f"Warning: Could not read {img_path}, skipping.")
        continue

    h, w, _ = frame.shape
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    if len(faces) == 0:
        print(f"[NO FACE] {filename}")
        continue

    annotated = frame.copy()
    base_name = os.path.splitext(filename)[0]

    for idx, (x, y, fw, fh) in enumerate(faces):
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)

        # Crop face and save
        face_crop = frame[y1:y2, x1:x2]
        face_path = os.path.join(FACES_DIR, f"{base_name}_face_{idx}.jpg")
        cv.imwrite(face_path, face_crop)
        total_faces += 1

        # Draw bounding box on annotated image
        cv.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv.putText(
            annotated, f"Face {idx}", (x1, max(20, y1 - 8)),
            cv.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    out_path = os.path.join(OUTPUTS_DIR, f"detected_{filename}")
    cv.imwrite(out_path, annotated)
    print(f"[DETECTED {len(faces)}] {filename} -> saved box & crops")

print(f"\nDone! Total cropped faces saved: {total_faces} in '{FACES_DIR}/'.")