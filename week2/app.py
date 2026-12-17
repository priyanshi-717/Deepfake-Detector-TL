import streamlit as st
import cv2
import numpy as np

from PIL import Image
from face_detector import create_detector, extract_faces
from classifier import classify_face

st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Deepfake Detection System")

st.subheader("AI-Powered Image Deepfake Detector")

st.write(
    "Upload an image to analyse whether the detected "
    "faces are real or AI-manipulated."
)

st.info("Powered by MediaPipe and Vision Transformer")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

    except (OSError, ValueError):
        st.error("Invalid or corrupted image. Please upload a valid image.")
        st.stop()

    st.image(image, caption="Uploaded Image", width=300)

    st.success("Image uploaded successfully!")

    if st.button("Detect Deepfake"):

        with st.spinner("Analysing image..."):

            frame = cv2.cvtColor(
                np.array(image),
                cv2.COLOR_RGB2BGR
            )

            with create_detector() as detector:
                faces = extract_faces(frame, detector)

            if len(faces) == 0:

                st.warning("No face detected in the image.")

            else:

                st.success(f"{len(faces)} face(s) detected!")

                # Full image analysis

                st.header("Full Image Analysis")

                full_prediction, full_confidence, full_scores = classify_face(image)

                st.write(f"Prediction: **{full_prediction}**")

                st.metric(
                    "Full Image Confidence",
                    f"{full_confidence:.2f}%"
                )

                for label, score in full_scores.items():

                    st.write(f"{label}: {score:.2f}%")

                    st.progress(score / 100)

                st.info(
                    "If full-image and face-level predictions disagree, "
                    "treat the result as inconclusive."
                )

                st.divider()

                # Face-level analysis

                st.header("Face-Level Analysis")

                for i, face in enumerate(faces):

                    st.subheader(f"Face {i+1}")

                    face_rgb = cv2.cvtColor(
                        face,
                        cv2.COLOR_BGR2RGB
                    )

                    face_image = Image.fromarray(face_rgb)

                    st.image(face_image, width=200)

                    prediction, confidence, scores = classify_face(face_image)

                    st.write(f"Prediction: **{prediction}**")

                    if full_prediction != prediction:
                        st.warning(
                            "Inconclusive: Full-image and face-level "
                            "predictions disagree."
                        )
                    else:
                        st.info(
                            f"Consistent prediction: {prediction}. "
                            "This does not guarantee authenticity."
                        )

                    st.metric(
                        "Model Confidence",
                        f"{confidence:.2f}%"
                    )

                    for label, score in scores.items():

                        st.write(f"{label}: {score:.2f}%")

                        st.progress(score / 100)

                st.caption(
                    "Model predictions may be incorrect and "
                    "should not be treated as definitive proof."
                )