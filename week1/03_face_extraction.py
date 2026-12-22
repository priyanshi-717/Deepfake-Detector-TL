import cv2
import os

video_path = "sample.mp4"
cropped_faces_dir = "week1/sample_outputs/cropped_faces"
bbox_preview_dir = "week1/sample_outputs/bbox_previews"

os.makedirs(cropped_faces_dir, exist_ok=True)
os.makedirs(bbox_preview_dir, exist_ok=True)

# 1. Load OpenCV's built-in pre-trained Haar Cascade face detector
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError("Place a 'sample.mp4' file in the main project folder first.")

fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
frame_idx = 0
faces_saved = 0
no_face_frames = 0

print("Running Face Detection & Cropping pipeline...")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Process 1 frame per second
    if frame_idx % fps == 0:
        gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60)
        )

        # Handle cases where no face is detected
        if len(faces) == 0:
            no_face_frames += 1
            print(f"[Frame {frame_idx}] No face detected — skipping.")
        else:
            annotated_frame = frame.copy()

            for (x, y, w, h) in faces:
                # Draw green bounding box and label
                cv2.rectangle(annotated_frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(
                    annotated_frame,
                    "Face Detected",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # Crop and save the detected face
                cropped_face = frame[y:y + h, x:x + w]
                if cropped_face.size > 0:
                    face_path = os.path.join(cropped_faces_dir, f"face_{faces_saved:03d}.jpg")
                    cv2.imwrite(face_path, cropped_face)
                    faces_saved += 1

            # Save bounding-box preview image for PR documentation
            preview_path = os.path.join(bbox_preview_dir, f"bbox_frame_{frame_idx}.jpg")
            cv2.imwrite(preview_path, annotated_frame)

    frame_idx += 1

cap.release()
print(f"Pipeline Complete! Saved {faces_saved} cropped faces | Frames with no face: {no_face_frames}")
