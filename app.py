import logging
import streamlit as st
import cv2
import numpy as np
import tempfile
import os

from PIL import Image
from face_detector import create_detector, extract_faces
from classifier import classify_face
from video_processor import classify_video


st.set_page_config(
    page_title="Deepfake Detection",
    page_icon="🔍",
    layout="centered"
)

st.caption("MEDIA FORENSICS  /  RESEARCH DEMO")
st.title("Deepfake detection")
st.write("Explore how a vision transformer scores faces in a photo or short video.")
st.info("Experimental model. It flagged 22 of 53 manipulated videos in our test. "
        "A low score cannot confirm that a face is real.")
with st.expander("How to read the scores"):
    st.write("MediaPipe locates faces. A vision transformer scores each crop. "
             "The percentages are model outputs, not verified probabilities.")
    st.write("With maximum aggregation, 61 of 106 videos were correct (57.55%). "
             "The model also flagged 12 genuine videos and could not score four videos. "
             "These results apply to video only.")
st.caption("Use media you have permission to share. Upload limit 40 MB.")
# Detection mode selection

mode = st.radio(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"],
    horizontal=True
)

st.divider()


# =====================================
# IMAGE DETECTION
# =====================================

if mode == "Image Detection":

    st.header("Analyse a photo")

    st.write(
        "Upload an image to analyse whether the detected "
        "faces are real or AI-manipulated."
    )

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"],
        max_upload_size=40
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file)
            if image.width * image.height > 16000000:
                st.error("Please resize the image to 16 megapixels or less.")
                st.stop()
            image = image.convert("RGB")

        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Invalid or corrupted image.")
            st.stop()

        st.image(image, caption="Uploaded Image", width=300)

        st.success("Image uploaded successfully!")

        if st.button("Analyse image", type="primary"):

            stage = "image conversion"
            try:
                with st.spinner("Analysing image..."):

                    frame = cv2.cvtColor(
                        np.array(image),
                        cv2.COLOR_RGB2BGR
                    )

                    stage = "face detector initialization"
                    with create_detector() as detector:
                        stage = "face extraction"
                        faces = extract_faces(frame, detector)

                    if len(faces) == 0:

                        st.warning("No face detected in the image.")

                    else:

                        st.success(f"{len(faces)} face(s) detected!")

                        # Full image analysis

                        st.header("Full Image Analysis")

                        stage = "full image classification"
                        full_prediction, full_confidence, full_scores = classify_face(image)

                        st.write(f"Prediction: **{full_prediction}**")

                        st.metric(
                            "Full image model score",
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

                            stage = "face classification"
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
                                "Model score",
                                f"{confidence:.2f}%"
                            )

                            for label, score in scores.items():

                                st.write(f"{label}: {score:.2f}%")

                                st.progress(score / 100)


            except (ValueError, OSError, RuntimeError, cv2.error):
                logging.exception("Image analysis failed during %s", stage)
                st.error(f"Image analysis failed during {stage}. Check the app logs.")

# =====================================
# VIDEO DETECTION
# =====================================

elif mode == "Video Detection":

    st.header("Analyse a short video")

    st.write(
        "Upload a short video to detect potentially "
        "AI-manipulated faces across sampled frames."
    )

    uploaded_video = st.file_uploader(
        "Choose a video",
        type=["mp4", "mov", "avi"],
        max_upload_size=40
    )

    if uploaded_video is not None:

        st.video(uploaded_video.getvalue())

        st.success("Video uploaded successfully!")
        num_samples = st.slider(
            "Number of frames to analyse",
            min_value=5,
            max_value=30,
            value=10,
            step=5
        )

        st.caption(
            "More frames provide broader video coverage "
            "but require more processing time."
        )
        aggregation = st.selectbox(
            "Aggregation Strategy",
            options=["maximum", "mean", "top3"],
            format_func=lambda method: {
                "maximum": "Maximum (Experimental default)",
                "mean": "Mean",
                "top3": "Top 3 Average"
            }[method]
        )

        st.caption(
            "Maximum uses the highest frame score. "
            "Mean considers all analysed frames. "
            "Top 3 averages up to three highest scores."
        )

        if st.button("Analyse video", type="primary"):

            temp_path = None

            try:

                # Create a temporary video file

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=os.path.splitext(uploaded_video.name)[1]
                ) as temp_file:

                    temp_path = temp_file.name

                    temp_file.write(uploaded_video.getbuffer())

                # Run video classification

                with st.spinner("Analysing video frames..."):

                    result = classify_video(temp_path, num_samples,aggregation=aggregation)

                st.header("Video Analysis Result")
                st.write(f"Aggregation strategy: **{aggregation}**")

                if result["label"] == "Inconclusive":

                    st.warning(
                        "Unable to classify the video. "
                        "No faces detected."
                    )

                else:

                    if result["label"] == "Deepfake":

                        st.warning("Model prediction: Fake (unverified)")

                    else:

                        st.info("Model prediction: Real (unverified)")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Real score",
                        f"{result['realism_score']:.2f}%"
                    )

                    col2.metric(
                        "Deepfake Score",
                        f"{result['deepfake_score']:.2f}%"
                    )

                    st.write("Overall Deepfake Score")

                    st.progress(result["deepfake_score"] / 100)
                    st.subheader("Frame-wise Deepfake Analysis")

                    st.line_chart(
                        result["frame_results"],
                        x="frame_index",
                        y="deepfake_score",
                        x_label="Video Frame Index",
                        y_label="Deepfake Score (%)"
                    )

                    st.caption(
                        "Higher scores indicate frames that the model "
                        "considers more likely to be manipulated."
                    )

                st.write(
                    f"Frames analysed: "
                    f"{result['frames_analysed']}/"
                    f"{result['frames_sampled']}"
                )

            except (ValueError, OSError, RuntimeError, cv2.error):

                logging.exception("Video analysis failed")
                st.error("Could not analyse this video. Try a lower resolution MP4 or fewer frames.")

            finally:

                # Delete temporary video

                if temp_path is not None and os.path.exists(temp_path):

                    try:
                        os.remove(temp_path)
                    except OSError:
                        st.warning("Unable to delete the temporary video.")


# General disclaimer

st.divider()

st.caption(
    "Model predictions may be incorrect and should not "
    "be treated as definitive proof of authenticity."
)