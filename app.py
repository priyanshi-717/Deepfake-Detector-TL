
import streamlit as st
import cv2
import numpy as np

from PIL import Image, UnidentifiedImageError

from ivf.face_detection.face_detection import (
    FaceDetector,
    options,
    detect_faces_in_image
)


# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Deepfake Image Detector")

st.write(
    "Upload an image to detect faces and classify each "
    "face as REAL or FAKE using our fine-tuned ViT model."
)


# ---------------------------------
# LOAD CLASSIFIER ONLY ONCE
# ---------------------------------

@st.cache_resource
def load_classifier():

    from models import deepfake_classifier

    return deepfake_classifier


# ---------------------------------
# IMAGE UPLOAD
# ---------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp"]
)


if uploaded_file is not None:

    try:

        # Read uploaded image
        pil_image = Image.open(uploaded_file).convert("RGB")

        image_rgb = np.array(pil_image)

        # Convert RGB to OpenCV BGR
        image_bgr = cv2.cvtColor(
            image_rgb,
            cv2.COLOR_RGB2BGR
        )

        st.subheader("Original Image")

        st.image(
            image_rgb,
            caption="Uploaded image",
            use_container_width=True
        )

        # ---------------------------------
        # FACE DETECTION
        # ---------------------------------

        st.subheader("Face Detection")

        with st.spinner("Detecting faces..."):

            with FaceDetector.create_from_options(options) as detector:

                face_results, annotated = detect_faces_in_image(
                    image_bgr,
                    detector
                )

        annotated_rgb = cv2.cvtColor(
            annotated,
            cv2.COLOR_BGR2RGB
        )

        st.image(
            annotated_rgb,
            caption="Detected faces and crop regions",
            use_container_width=True
        )

        # ---------------------------------
        # HANDLE NO FACE
        # ---------------------------------

        if not face_results:

            st.warning(
                "No faces detected. Please upload an image "
                "containing a clearly visible face."
            )

        else:

            st.success(
                f"Detected {len(face_results)} face(s)."
            )

            # ---------------------------------
            # LOAD V1 CLASSIFIER
            # ---------------------------------

            with st.spinner("Loading deepfake classifier..."):

                classifier = load_classifier()

            st.subheader("Deepfake Classification Results")

            # ---------------------------------
            # CLASSIFY EACH FACE
            # ---------------------------------

            for face in face_results:

                face_number = face["face_number"]
                face_crop = face["crop"]

                st.markdown("---")

                st.markdown(f"### Face {face_number}")

                col1, col2 = st.columns(2)

                with col1:

                    face_rgb = cv2.cvtColor(
                        face_crop,
                        cv2.COLOR_BGR2RGB
                    )

                    st.image(
                        face_rgb,
                        caption=f"Extracted Face {face_number}",
                        use_container_width=True
                    )

                with col2:

                    try:

                        predicted_label, scores = (
                            classifier.predict_face(face_crop)
                        )

                        if predicted_label == "REAL":

                            st.success(
                                f"Prediction: {predicted_label}"
                            )

                        else:

                            st.error(
                                f"Prediction: {predicted_label}"
                            )

                        st.write("Confidence scores:")

                        st.metric(
                            "REAL",
                            f"{scores['REAL']:.2f}%"
                        )

                        st.metric(
                            "FAKE",
                            f"{scores['FAKE']:.2f}%"
                        )

                        st.caption(
                            "These are model confidence scores, "
                            "not a guarantee of authenticity."
                        )

                    except Exception as error:

                        st.error(
                            f"Classification failed for Face "
                            f"{face_number}: {error}"
                        )

    except (UnidentifiedImageError, OSError):

        st.error(
            "Invalid image file. Please upload a valid image."
        )

    except Exception as error:

        st.error(f"An error occurred: {error}")


st.markdown("---")

st.caption(
    "Deepfake Detector | Week 2 MVP | "
    "MediaPipe Face Detection + Fine-tuned Vision Transformer"
)
