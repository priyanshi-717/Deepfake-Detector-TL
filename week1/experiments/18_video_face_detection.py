import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from display_utils import show_image


import cv2
import mediapipe as mp
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent

video_path = base_dir / "sample_inputs" / "sample.mp4"
model_path = base_dir / "models" / "blaze_face_short_range.tflite"

# Configure face detector
base_options = python.BaseOptions(
    model_asset_path=str(model_path)
)

options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.5
)

# Open video
cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Could not open video.")

fps = cap.get(cv2.CAP_PROP_FPS)

if not math.isfinite(fps) or fps <= 0:
    cap.release()
    raise RuntimeError("Invalid video FPS.")

delay = max(1, round(1000 / fps))

frame_index = 0
frames_with_faces = 0
total_detections = 0
last_timestamp = -1

try:
    with vision.FaceDetector.create_from_options(options) as detector:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            height, width = frame.shape[:2]

            # Calculate increasing timestamp
            timestamp_ms = max(
                last_timestamp + 1,
                int(frame_index * 1000 / fps)
            )

            last_timestamp = timestamp_ms

            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(
                frame, cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            # Perform face detection
            result = detector.detect_for_video(
                mp_image, timestamp_ms
            )

            num_faces = len(result.detections)

            total_detections += num_faces

            if num_faces > 0:
                frames_with_faces += 1

            # Draw bounding boxes and keypoints
            for detection in result.detections:

                bbox = detection.bounding_box

                x = bbox.origin_x
                y = bbox.origin_y
                w = bbox.width
                h = bbox.height

                confidence = detection.categories[0].score

                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"Face: {confidence:.2f}",
                    (x, max(20, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                for keypoint in detection.keypoints:

                    kx = int(keypoint.x * width)
                    ky = int(keypoint.y * height)

                    cv2.circle(
                        frame,
                        (kx, ky),
                        4,
                        (0, 0, 255),
                        -1
                    )

            # Display face count
            cv2.putText(
                frame,
                f"Faces: {num_faces}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            # Resize only for display
            scale = min(
                1200 / width,
                700 / height,
                1.0
            )

            display_frame = cv2.resize(
                frame,
                (
                    max(1, int(width * scale)),
                    max(1, int(height * scale))
                ),
                interpolation=cv2.INTER_AREA
            )

            show_image(
                "Video Face Detection",
                display_frame
            )

            frame_index += 1

            if cv2.waitKey(delay) & 0xFF == ord("q"):
                break

finally:
    cap.release()
    cv2.destroyAllWindows()

print("\nVideo processing completed!")
print("Total frames processed:", frame_index)
print("Frames containing detected faces:", frames_with_faces)
print("Total face detections:", total_detections)

if frame_index > 0:
    coverage = frames_with_faces / frame_index * 100
    print(f"Face detection coverage: {coverage:.2f}%")
