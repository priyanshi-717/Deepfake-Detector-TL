import urllib.request
import os
import glob
import cv2
import mediapipe as mp

MODEL_PATH = "data/models/blaze_face_short_range.tflite"
OUTPUT_DIR = "data/faces"
MARGIN = 0.2          # 20% extra space around the face
FACE_SIZE = 224       # final crop size for the model


MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")


def ensure_model():
    """Download the face detector model if it isn't on this computer yet."""
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading face detector model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def create_detector(min_confidence=0.5):
    ensure_model()
    # Load mediapipe's face detector
    options = mp.tasks.vision.FaceDetectorOptions(base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
                                                  running_mode=mp.tasks.vision.RunningMode.IMAGE,
                                                  min_detection_confidence=min_confidence,
                                                  )
    return mp.tasks.vision.FaceDetector.create_from_options(options)


def crop_faces(image_bgr, detector, verbose=True):
    """Find all faces in a BGR image. Return a list of 224x224 BGR face crops."""
    h, w = image_bgr.shape[:2]

    # MediaPipe needs RGB, wrapped in its own Image type
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = detector.detect(mp_image)

    crops = []
    for det in result.detections:
        box = det.bounding_box
        score = det.categories[0].score

        # Centre of the face and size of the square (with margin)
        cx = box.origin_x + box.width // 2
        cy = box.origin_y + box.height // 2
        side = int(max(box.width, box.height) * (1 + 2 * MARGIN))

        # Square around the centre, clamped to the image borders
        x1 = max(0, cx - side // 2)
        y1 = max(0, cy - side // 2)
        x2 = min(w, cx + side // 2)
        y2 = min(h, cy + side // 2)

        face = image_bgr[y1:y2, x1:x2]
        face = cv2.resize(face, (FACE_SIZE, FACE_SIZE),
                          interpolation=cv2.INTER_AREA)
        crops.append(face)

        if verbose:
            print(f"face found: score {score:.2f}, box x={box.origin_x} y={box.origin_y} "
                  f"w={box.width} h={box.height}")

    return crops


if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    detector = create_detector()

    # Run on your photo + every extracted video frame
    paths = ["data/samples/face1.jpg", "data/samples/fake1.jpg", "data/samples/selfie1.jpeg"] + \
        sorted(glob.glob("data/frames/*.jpg"))

    total = 0
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            print(f"Could not read {path}")
            continue

        name = os.path.splitext(os.path.basename(path))[0]
        print(f"{name}:")
        faces = crop_faces(img, detector)
        if not faces:
            print("  no face found")

        for j, face in enumerate(faces):
            cv2.imwrite(f"{OUTPUT_DIR}/{name}_face{j}.jpg", face)
        total += len(faces)

    print(f"\nSaved {total} face crops to {OUTPUT_DIR}/")
