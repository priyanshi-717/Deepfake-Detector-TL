
import streamlit as st
from PIL import Image, ImageOps

from detector import (
    load_model,
    analyze_image,
    create_detector,
    FACE_MODEL_PATH,
    MODEL_ID
)

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)

# -----------------------------------
# Load models only once
# -----------------------------------

@st.cache_resource
def initialize_classifier():
    return load_model()


@st.cache_resource
def initialize_face_detector(confidence):

    return create_detector(
        str(FACE_MODEL_PATH),
        confidence=confidence
    )


# -----------------------------------
# Application header
# -----------------------------------

st.title("🔍 Deepfake Detector")

st.markdown(
    "AI-powered facial manipulation detection "
    "using MediaPipe and Vision Transformers."
)

st.divider()

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.header("Detection Settings")

detection_confidence = st.sidebar.slider(
    "Face detection confidence",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.1
)

padding = st.sidebar.slider(
    "Face crop padding",
    min_value=0.0,
    max_value=0.5,
    value=0.2,
    step=0.05
)

st.sidebar.divider()

st.sidebar.subheader("Model Information")
st.sidebar.write("Architecture: Vision Transformer")
st.sidebar.write("Face detector: MediaPipe BlazeFace")
st.sidebar.write("Classifier:", MODEL_ID)

# -----------------------------------
# Image upload
# -----------------------------------

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = ImageOps.exif_transpose(
            Image.open(uploaded_file)
        ).convert("RGB")

    except Exception:
        st.error("Unable to read the uploaded image.")
        st.stop()

    st.subheader("Uploaded Image")
    st.image(image, width=400)

    if st.button(
        "Analyze Image",
        type="primary",
        use_container_width=True
    ):

        with st.spinner("Analyzing image..."):

            try:
                processor, model = initialize_classifier()

                face_detector = initialize_face_detector(
                    detection_confidence
                )

                result = analyze_image(
                    image,
                    face_detector,
                    processor,
                    model,
                    padding=padding
                )

            except Exception as error:
                st.error(f"Analysis failed: {error}")
                st.stop()

        st.divider()
        st.subheader("Analysis Results")

        faces = result["faces"]

        if result["face_count"] == 0:

            st.warning(
                "No faces detected. Try a clearer "
                "image or lower the detection confidence."
            )

        else:

            fake_count = sum(
                face["label"].lower() == "fake"
                for face in faces
            )

            real_count = len(faces) - fake_count

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Faces Detected",
                result["face_count"]
            )

            col2.metric("Predicted Real", real_count)
            col3.metric("Predicted Fake", fake_count)

            col4.metric(
                "Processing Time",
                f"{result['processing_time']:.2f}s"
            )

            if fake_count > 0:
                st.warning(
                    "Potential facial manipulation detected."
                )
            else:
                st.info(
                    "No facial manipulation flagged "
                    "by the current model."
                )

            # Image comparison
            left, right = st.columns(2)

            with left:
                st.markdown("### Original Image")
                st.image(
                    image,
                    use_container_width=True
                )

            with right:
                st.markdown("### Analyzed Image")
                st.image(
                    result["annotated_image"],
                    use_container_width=True
                )

            # Individual face results
            st.divider()
            st.subheader("Individual Face Analysis")

            for face in faces:

                with st.container(border=True):

                    left, right = st.columns([1, 3])

                    with left:

                        st.image(
                            face["face"],
                            caption=f"Face {face['face_id']}",
                            use_container_width=True
                        )

                    with right:

                        label = face["label"]

                        st.markdown(
                            f"### Face {face['face_id']}"
                        )

                        if label.lower() == "fake":
                            st.error(f"Prediction: {label}")
                        else:
                            st.success(f"Prediction: {label}")

                        st.write(
                            f"Model confidence: "
                            f"{face['confidence'] * 100:.2f}%"
                        )

                        for name, probability in (
                            face["probabilities"].items()
                        ):

                            st.write(
                                f"{name}: "
                                f"{probability * 100:.2f}%"
                            )

                            st.progress(float(probability))

                        st.caption(
                            f"Inference time: "
                            f"{face['inference_time']:.3f}s"
                        )

else:
    st.info("Upload an image to begin detection.")

st.divider()

st.caption(
    "Experimental deepfake detection system. "
    "Model predictions are not definitive proof "
    "of image authenticity."
)
