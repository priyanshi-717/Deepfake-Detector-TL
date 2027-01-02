import streamlit as st
import mediapipe as mp
import numpy as np

from PIL import Image, UnidentifiedImageError
from pathlib import Path
from inference import predict_image

# Page configuration
st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "blaze_face_short_range.tflite"
CLOSEUP_THRESHOLD = 0.50  # Only skip cropping if the largest face covers >50% of the frame


# Initialize Face Detector
@st.cache_resource
def load_face_detector():

    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        min_detection_confidence=0.3
    )

    return mp.tasks.vision.FaceDetector.create_from_options(options)


# Application heading
st.title("🔍 Deepfake Detection System")

st.write(
    "Upload an image to detect whether the faces "
    "are Real or AI-Manipulated."
)

st.divider()

st.header("Upload Image")

# Image uploader
uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"]
)


if uploaded_file is not None:

    try:
        # Read uploaded image
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as e:
        st.error(
            f"Invalid or corrupted image. "
            f"Please upload a valid JPG, JPEG, PNG or WebP file. ({type(e).__name__}: {e})"
        )
        st.stop()

    try:
        st.subheader("Original Image")

        st.image(
            image,
            caption="Uploaded Image",
            width=500
        )

        # Convert PIL image to NumPy array
        rgb_img = np.array(image)

        height, width = rgb_img.shape[:2]

        # Create MediaPipe image
        mp_img = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_img
        )

        # Load face detector
        detector = load_face_detector()

        # Detect faces
        results = detector.detect(mp_img)

        if not results.detections:

            st.warning("No faces detected in this image.")

        else:

            st.header("Detection Results")

            # Find the largest detected face
            largest_detection = max(
                results.detections,
                key=lambda d: d.bounding_box.width * d.bounding_box.height
            )
            lb = largest_detection.bounding_box

            # If the largest face fills >50% of the frame, treat it as a single close-up
            # (this ignores tiny false-positive boxes from sunglasses/shadows)
            if (lb.width / width) > CLOSEUP_THRESHOLD or (lb.height / height) > CLOSEUP_THRESHOLD:
                detections_to_process = [largest_detection]
                is_closeup = True
            else:
                detections_to_process = results.detections
                is_closeup = False

            st.success(
                f"Total faces detected: {len(detections_to_process)}"
            )

            # Always create 4 columns so 1 face doesn't stretch full-screen
            num_cols = 4
            cols = st.columns(num_cols, gap="medium")

            for i, detection in enumerate(detections_to_process):

                # Get bounding box
                bbox = detection.bounding_box

                x = bbox.origin_x
                y = bbox.origin_y
                w = bbox.width
                h = bbox.height

                if is_closeup:
                    face_image = image
                else:
                    # Calculate safe coordinates with 25% padding
                    pad_x = int(w * 0.25)
                    pad_y = int(h * 0.25)

                    x1 = max(0, x - pad_x)
                    y1 = max(0, y - pad_y)
                    x2 = min(width, x + w + pad_x)
                    y2 = min(height, y + h + pad_y)

                    # Crop face
                    face_rgb = rgb_img[y1:y2, x1:x2]

                    if face_rgb.size == 0:
                        st.warning(f"Unable to crop Face {i+1}.")
                        continue

                    # Convert NumPy array to PIL image
                    face_image = Image.fromarray(face_rgb)

                # Put each face and its classification inside its column
                with cols[i % num_cols]:
                    st.subheader(f"Face {i+1}")

                    if is_closeup:
                        st.info("Close-up — using full image.")

                    st.image(
                        face_image,
                        caption=f"Extracted Face {i+1}",
                        width=250
                    )

                    # Deepfake classification
                    try:
                        prediction, scores = predict_image(face_image)
                        prediction = str(prediction).strip()

                        st.write("**Classification**")

                        if prediction.lower() == "real":
                            st.success(f"Prediction: {prediction}")
                        elif prediction.lower() in ("fake", "ai-manipulated"):
                            st.error(f"Prediction: {prediction}")
                        else:
                            st.info(f"Prediction: {prediction}")

                        # Display confidence scores
                        st.write("**Confidence Scores**")

                        for label, score in scores.items():
                            score = float(score)
                            st.write(f"{label}: {score:.2f}%")
                            st.progress(
                                min(max(score / 100, 0.0), 1.0)
                            )

                    except Exception as e:
                        st.error(f"Classification failed for Face {i+1}: {e}")

    except Exception as e:

        st.error(f"Something went wrong: {type(e).__name__}: {e}")