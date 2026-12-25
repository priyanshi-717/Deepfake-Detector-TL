
import cv2
import mediapipe as mp
import os
import urllib.request
import sys

#  FOLDER PATHS


base_dir = os.path.dirname(os.path.abspath(__file__))

video_dir = os.path.abspath(
    os.path.join(
        base_dir,
        "..",
        "video",
        "extracted_frames"
    )
)

faces_dir = os.path.join(base_dir, "detected_faces")
annotated_dir = os.path.join(base_dir, "annotated_frames")

model_path = os.path.join(
    base_dir,
    "blaze_face_full_range.tflite"
)

os.makedirs(faces_dir, exist_ok=True)
os.makedirs(annotated_dir, exist_ok=True)

extensions = (".jpg", ".jpeg", ".png", ".bmp")

print("\n========== FACE DETECTION ==========")
print("Python:", sys.executable)
print("Input:", video_dir)
print("Faces:", faces_dir)
print("Annotated:", annotated_dir)



# DOWNLOAD MODEL


model_url = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_full_range/float16/1/"
    "blaze_face_full_range.tflite"
)

if not os.path.exists(model_path):

    print("\nDownloading MediaPipe model...")

    urllib.request.urlretrieve(
        model_url,
        model_path
    )

print("Model exists:", os.path.exists(model_path))


#  MEDIAPIPE FACE DETECTOR


BaseOptions = mp.tasks.BaseOptions
FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions

options = FaceDetectorOptions(
    base_options=BaseOptions(
        model_asset_path=model_path
    ),
    min_detection_confidence=0.3,
    min_suppression_threshold=0.3
)


# CREATE LARGER FACE CROP
def create_face_crop(image, x1, y1, x2, y2):

    height, width = image.shape[:2]
    face_width = x2 - x1
    face_height = y2 - y1

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    # Include surrounding head and background
    expansion_factor = 2.5

    crop_size = int(
        max(face_width, face_height) * expansion_factor
    )

    crop_size = max(crop_size, 160)
    # Keep crop square and inside original image
    crop_size = min(crop_size, width, height)

    crop_x1 = center_x - crop_size // 2
    crop_y1 = center_y - crop_size // 2

    crop_x1 = max(0, min(crop_x1, width - crop_size))
    crop_y1 = max(0, min(crop_y1, height - crop_size))

    crop_x2 = crop_x1 + crop_size
    crop_y2 = crop_y1 + crop_size

    cropped = image[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    return cropped, (crop_x1, crop_y1, crop_x2, crop_y2)



#  PROCESS ONE FRAME


# PROCESS ONE IMAGE - WEEK 2 REUSABLE FUNCTION

def detect_faces_in_image(image, detector):

    if image is None or image.size == 0:
        raise ValueError("Invalid or empty image.")

    height, width = image.shape[:2]
    annotated = image.copy()

    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    results = detector.detect(mp_image)
    detections = results.detections or []

    face_results = []

    print("Faces detected:", len(detections))

    for i, detection in enumerate(detections):

        confidence = detection.categories[0].score
        bbox = detection.bounding_box

        x1 = max(0, bbox.origin_x)
        y1 = max(0, bbox.origin_y)

        x2 = min(width, bbox.origin_x + bbox.width)
        y2 = min(height, bbox.origin_y + bbox.height)

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(
            annotated,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            3
        )

        cropped, crop_coordinates = create_face_crop(
            image, x1, y1, x2, y2
        )

        if cropped.size == 0:
            continue

        cx1, cy1, cx2, cy2 = crop_coordinates

        cv2.rectangle(
            annotated,
            (cx1, cy1),
            (cx2, cy2),
            (255, 0, 0),
            2
        )

        face_results.append({
            "face_number": i + 1,
            "crop": cropped,
            "bbox": (x1, y1, x2, y2),
            "crop_bbox": crop_coordinates,
            "detection_confidence": confidence
        })

    return face_results, annotated


# PROCESS ONE FRAME - WEEK 1 VIDEO WORKFLOW

def detect_faces(image, filename, detector):

    print("\nProcessing:", filename)

    face_results, annotated = detect_faces_in_image(
        image, detector
    )

    saved_count = 0

    for face in face_results:

        i = face["face_number"]
        cropped = face["crop"]

        face_name = (
            f"{os.path.splitext(filename)[0]}"
            f"_face_{i}.jpg"
        )

        face_path = os.path.join(faces_dir, face_name)

        if cv2.imwrite(
            face_path,
            cropped,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        ):
            print("Saved face:", face_path)
            saved_count += 1
        else:
            print("ERROR saving face:", face_path)

    annotated_path = os.path.join(annotated_dir, filename)

    if cv2.imwrite(annotated_path, annotated):
        print("Annotated frame saved:", annotated_path)
    else:
        print("ERROR saving annotated frame!")

    print("Faces saved in this frame:", saved_count)

    return face_results

#  PROCESS ALL EXTRACTED FRAMES


def process_video_frames():

    print("\n========== STARTING FRAME PROCESSING ==========")

    if not os.path.isdir(video_dir):

        print("ERROR: Input folder does not exist!")
        return

    files = sorted(
        f for f in os.listdir(video_dir)
        if f.lower().endswith(extensions)
    )

    print("Total frames found:", len(files))

    if not files:

        print("No images found in extracted_frames!")
        return

    total_faces = 0
    processed_frames = 0

    with FaceDetector.create_from_options(options) as detector:

        for filename in files:

            image_path = os.path.join(
                video_dir,
                filename
            )

            image = cv2.imread(image_path)

            if image is None:

                print("Cannot read:", filename)
                continue

            processed_frames += 1

            print(
                f"\nFrame {processed_frames}/{len(files)}"
            )

            detect_faces(
                image,
                filename,
                detector
            )

    print("\n========== PROCESSING SUMMARY ==========")
    print("Frames found:", len(files))
    print("Frames processed:", processed_frames)

    print("Detected faces folder:", faces_dir)
    print("Annotated frames folder:", annotated_dir)

    print(
        "Annotated files:",
        len(os.listdir(annotated_dir))
    )

    print(
        "Face files:",
        len(os.listdir(faces_dir))
    )

# 7. MAIN


if __name__ == "__main__":

    try:

        print("\nMAIN FUNCTION STARTED!")

        process_video_frames()

        print("\nFACE DETECTION COMPLETED!")

    except Exception as error:

        print("\nERROR OCCURRED:")
        print(error)

        raise

