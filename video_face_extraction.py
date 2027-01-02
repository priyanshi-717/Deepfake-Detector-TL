import cv2
import mediapipe as mp
import os

# Create output folders
os.makedirs("outputs/frames", exist_ok=True)
os.makedirs("outputs/faces", exist_ok=True)

# Initialize MediaPipe
BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
RunningMode = mp.tasks.vision.RunningMode

options = FaceDetectorOptions(
    base_options=BaseOptions(
        model_asset_path="models/blaze_face_short_range.tflite"
    ),
    running_mode=RunningMode.IMAGE,
    min_detection_confidence=0.3
)

# Load video
cap = cv2.VideoCapture("samples/videos/test.mp4")

if not cap.isOpened():
    print("Video not found!")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

print("FPS:", fps)
print("Total frames:", int(total_frames))

frame_interval = max(1, round(fps))

frame_no = 0
saved_frames = 0
saved_faces = 0

# Initialize detector
with FaceDetector.create_from_options(options) as detector:

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        if frame_no % frame_interval == 0:

            saved_frames += 1

            height, width = frame.shape[:2]

            # Save frame
            frame_path = f"outputs/frames/frame_{saved_frames}.jpg"
            cv2.imwrite(frame_path, frame)

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            mp_frame = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Detect faces
            results = detector.detect(mp_frame)

            if results.detections:

                print(
                    f"Frame {saved_frames}: "
                    f"{len(results.detections)} face(s) detected"
                )

                for detection in results.detections:

                    bbox = detection.bounding_box

                    x = bbox.origin_x
                    y = bbox.origin_y
                    w = bbox.width
                    h = bbox.height

                    x1 = max(0, x)
                    y1 = max(0, y)
                    x2 = min(width, x + w)
                    y2 = min(height, y + h)

                    face = frame[y1:y2, x1:x2]

                    if face.size == 0:
                        continue

                    saved_faces += 1

                    face_path = (
                        f"outputs/faces/face_{saved_faces}.jpg"
                    )

                    cv2.imwrite(face_path, face)

                    print("Saved:", face_path)

            else:
                print(f"Frame {saved_frames}: No face detected")

        frame_no += 1

cap.release()

print("\nVideo processing completed!")
print("Frames saved:", saved_frames)
print("Faces saved:", saved_faces)