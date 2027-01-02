import streamlit as st
from PIL import Image, ImageOps
import hashlib
import tempfile
from pathlib import Path
import pandas as pd

from detector import (
    load_classifier,
    analyze_image,
    analyze_video,
    create_detector,
    FACE_MODEL_PATH,
    AVAILABLE_MODELS,
    get_available_models
)

st.set_page_config(
    page_title="Deepfake Detector",
    page_icon="🔍",
    layout="wide"
)
# -----------------------------------
# Initialize session state
# -----------------------------------

if "image_result" not in st.session_state:
    st.session_state.image_result = None

if "video_result" not in st.session_state:
    st.session_state.video_result = None

if "image_signature" not in st.session_state:
    st.session_state.image_signature = None

if "video_signature" not in st.session_state:
    st.session_state.video_signature = None

def get_file_signature(uploaded_file):
    if uploaded_file is None:
        return None

    return hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

# -----------------------------------
# Load models only once
# -----------------------------------

@st.cache_resource
def initialize_classifier(model_name):
    return load_classifier(model_name)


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
    "using ResNet, EfficientNet and Vision Transformers."
)

st.divider()

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.header("Detection Settings")

available_models, unavailable_models = (
    get_available_models()
)

model_options = list(available_models.keys())

default_model = (
    "EfficientNet-B0"
    if "EfficientNet-B0" in model_options
    else "Vision Transformer"
)

selected_model = st.sidebar.selectbox(
    "Deepfake Detection Model",
    options=model_options,
    index=model_options.index(default_model)
)

model_name = available_models[selected_model]

if unavailable_models:

    with st.sidebar.expander(
        "Unavailable Models"
    ):

        st.caption(
            "The following models require "
            "locally installed trained weights."
        )

        for name, path in unavailable_models.items():

            st.write(f"**{name}**")
            st.code(
                f"week3/models/{path.name}",
                language="text"
            )

        st.info(
            "The pretrained Vision Transformer "
            "can be downloaded automatically "
            "during its first use."
        )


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
    max_value=1.0,
    value=0.2,
    step=0.05
)

st.sidebar.caption(
    "Predictions may be sensitive to crop size. "
    "Padding is an experimental setting."
)

st.sidebar.divider()

MODEL_INFORMATION = {
    "resnet18": {
        "architecture": "ResNet-18",
        "parameters": "11.18 million",
        "test_accuracy": "84.75%",
        "test_auc": "0.9492",
        "type": "Fine-tuned CNN"
    },
    "efficientnet_b0": {
        "architecture": "EfficientNet-B0",
        "parameters": "4.01 million",
        "test_accuracy": "83.45%",
        "test_auc": "0.9248",
        "type": "Fine-tuned CNN"
    },
    "vit": {
        "architecture": "ViT-Base/16",
        "parameters": "85.80 million",
        "test_accuracy": "98.70%",
        "test_auc": "0.9995",
        "type": "Pretrained baseline"
    }
}

info = MODEL_INFORMATION[model_name]

st.sidebar.subheader("Model Information")

st.sidebar.write(
    "Architecture:", info["architecture"]
)

st.sidebar.write(
    "Parameters:", info["parameters"]
)

st.sidebar.write(
    "Model type:", info["type"]
)

st.sidebar.write(
    "Face detector: MediaPipe BlazeFace"
)

st.sidebar.metric(
    "In-dataset test accuracy",
    info["test_accuracy"]
)

st.sidebar.metric(
    "Test ROC-AUC",
    info["test_auc"]
)

st.sidebar.caption(
    "Dataset-specific experimental metrics. "
    "They do not represent real-world accuracy."
)

if model_name == "vit":

    st.sidebar.caption(
        "Possible overlap between baseline "
        "training and evaluation datasets."
    )
detection_mode = st.radio(
    "Select Detection Mode",
    ["Image Detection", "Video Detection"],
    horizontal=True
)

st.divider()

# -----------------------------------
# Image upload
# -----------------------------------
def render_image_detection():
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"]
    )
    current_signature = (
        get_file_signature(uploaded_file),
        model_name,
        detection_confidence,
        padding
    )

    if current_signature != st.session_state.image_signature:

        st.session_state.image_result = None
        st.session_state.image_signature = current_signature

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

            st.session_state.image_result = None

            with st.spinner("Analyzing image..."):

                try:
                    processor, model = initialize_classifier(
                        model_name
                    )

                    face_detector = initialize_face_detector(
                        detection_confidence
                    )

                    st.session_state.image_result = analyze_image(
                        image,
                        face_detector,
                        processor,
                        model,
                        padding=padding
                    )

                except Exception as error:
                    st.error(f"Analysis failed: {error}")
                    st.stop()

        if st.session_state.image_result is not None:

            result = st.session_state.image_result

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

def render_video_detection():

    st.subheader("Video Deepfake Detection")

    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "avi", "mov", "mkv"]
    )

    num_frames = st.slider(
        "Number of frames to analyze",
        min_value=8,
        max_value=64,
        value=24,
        step=8
    )
    aggregation_options = {
        "Mean Fake Score": "mean",
        "Majority Voting": "majority",
        "Maximum Fake Score": "maximum"
    }

    selected_aggregation = st.selectbox(
        "Video Aggregation Method",
        options=list(aggregation_options.keys())
    )

    aggregation_method = aggregation_options[
        selected_aggregation
    ]
    current_signature = (
        get_file_signature(uploaded_video),
        model_name,
        detection_confidence,
        padding,
        num_frames
    )

    if current_signature != st.session_state.video_signature:

        st.session_state.video_result = None
        st.session_state.video_signature = current_signature

    st.caption(
        "Mean averages frame scores. Majority voting "
        "counts flagged frames. Maximum uses the "
        "highest frame score."
    )

    st.caption(
        "Frames are sampled evenly throughout "
        "the video."
    )

    if uploaded_video is None:
        st.info("Upload a video to begin detection.")
        return

    st.video(uploaded_video)

    if st.button(
        "Analyze Video",
        type="primary",
        use_container_width=True
    ):

        st.session_state.video_result = None
        

        progress_bar = st.progress(
            0,
            text="Initializing models..."
        )

        video_path = None

        try:

            processor, model = initialize_classifier(
                model_name
            )

            face_detector = initialize_face_detector(
                detection_confidence
            )

            # Save uploaded video temporarily
            suffix = Path(uploaded_video.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:
                video_path = Path(temp_file.name)

                temp_file.write(
                    uploaded_video.getvalue()
                )


            def update_progress(progress):

                progress_bar.progress(
                    float(progress),
                    text=f"Analyzing video: {progress:.0%}"
                )

            st.session_state.video_result = analyze_video(
                video_path,
                face_detector,
                processor,
                model,
                num_frames=num_frames,
                padding=padding,
                threshold=0.5,
                progress_callback=update_progress,
                aggregation=aggregation_method
            )

            progress_bar.empty()

        except Exception as error:

            progress_bar.empty()

            st.error(
                f"Video analysis failed: {error}"
            )

            return

        finally:

            if video_path is not None:
                video_path.unlink(missing_ok=True)
    if st.session_state.video_result is None:
        return

    result = st.session_state.video_result.copy()

    selected_result = result["aggregation_results"][
        aggregation_method
    ]

    result["label"] = selected_result["label"]

    result["fake_score"] = selected_result["fake_score"]

    result["aggregation"] = aggregation_method
    # -----------------------------------
    # Analysis summary
    # -----------------------------------

    st.divider()
    st.subheader("Video Analysis Results")

    score = result["fake_score"]

    if result["label"] == "Inconclusive":

        st.warning(
            "Inconclusive prediction: no valid face "
            "scores or a tied majority vote."
        )

    elif result["label"] == "Fake":

        st.warning(
            "Potential facial manipulation flagged "
            "by the selected model."
        )

    else:

        st.info(
            "No overall manipulation flagged "
            "by the selected model."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Model Prediction",
        result["label"]
    )

    score_labels = {
        "mean": "Mean Fake Score",
        "majority": "Fake Frame Percentage",
        "maximum": "Maximum Fake Score"
    }

    col2.metric(
        score_labels[aggregation_method],
        f"{score:.2%}" if score is not None else "N/A"
    )

    col3.metric(
        "Suspicious Frames",
        f"{result['suspicious_frames']} / "
        f"{result['valid_frames']}"
    )

    col4.metric(
        "Processing Time",
        f"{result['processing_time']:.2f}s"
    )
    st.subheader("Aggregation Comparison")

    aggregation_table = pd.DataFrame([
        {
            "Method": method.capitalize(),
            "Prediction": values["label"],
            "Score (%)": (
                round(values["fake_score"] * 100, 2)
                if values["fake_score"] is not None
                else None
            )
        }
        for method, values in
        result["aggregation_results"].items()
    ])

    st.dataframe(
        aggregation_table,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Majority score represents the proportion of "
        "flagged frames. Scores are not calibrated "
        "probabilities of manipulation."
)
    # Video information
    with st.expander("Video Information"):

        st.write(
            f"Duration: {result['duration']:.2f}s"
        )

        st.write(
            f"FPS: {result['fps']:.2f}"
        )

        st.write(
            "Total frames:", result["total_frames"]
        )

        st.write(
            "Requested frames:",
            result["requested_frames"]
        )

        st.write(
            "Successfully sampled:",
            result["sampled_frames"]
        )

        st.write(
            "Frames with faces:",
            result["valid_frames"]
        )

        st.write(
            "Total face detections:",
            result["total_faces"]
        )

    # -----------------------------------
    # Frame score timeline
    # -----------------------------------

    st.divider()
    st.subheader("Manipulation Score Timeline")

    valid_frames = [
        frame
        for frame in result["frame_results"]
        if frame["fake_score"] is not None
    ]

    if not valid_frames:

        st.info("No frame scores available.")
        return

    timeline = pd.DataFrame([
        {
            "Time (seconds)": frame["timestamp"],
            "Fake score": frame["fake_score"] * 100,
            "Threshold": 50.0
        }
        for frame in valid_frames
    ])

    st.line_chart(
        timeline,
        x="Time (seconds)",
        y=["Fake score", "Threshold"]
    )

    # -----------------------------------
    # Most suspicious frames
    # -----------------------------------

    st.divider()
    st.subheader("Highest-scoring Frames")

    ranked_frames = sorted(
        valid_frames,
        key=lambda frame: frame["fake_score"],
        reverse=True
    )

    top_frames = ranked_frames[:6]

    columns = st.columns(3)

    for index, frame in enumerate(top_frames):

        with columns[index % 3]:

            st.image(
                frame["annotated_image"],
                caption=(
                    f"Time: {frame['timestamp']:.2f}s | "
                    f"Fake score: "
                    f"{frame['fake_score']:.2%}"
                ),
                use_container_width=True
            )

    st.divider()
    st.subheader("Individual Frame Analysis")

    for frame in valid_frames:

        title = (
            f"Frame {frame['frame_number']} | "
            f"{frame['timestamp']:.2f}s | "
            f"{frame['prediction']} | "
            f"Fake score: {frame['fake_score']:.2%}"
        )

        with st.expander(title):

            st.image(
                frame["annotated_image"],
                caption="Detected faces in video frame",
                use_container_width=True
            )

            st.write(
                "Frame prediction:",
                frame["prediction"]
            )

            st.write(
                "Detected faces:",
                frame["face_count"]
            )

            for face in frame["faces"]:

                left, right = st.columns([1, 3])

                with left:

                    st.image(
                        face["face"],
                        caption=f"Face {face['face_id']}",
                        use_container_width=True
                    )

                with right:

                    if face["label"].lower() == "fake":
                        st.error(
                            f"Prediction: {face['label']}"
                        )
                    else:
                        st.success(
                            f"Prediction: {face['label']}"
                        )

                    st.write(
                        f"Model confidence: "
                        f"{face['confidence']:.2%}"
                    )

                    for name, probability in (
                        face["probabilities"].items()
                    ):

                        st.write(
                            f"{name}: {probability:.2%}"
                        )

                        st.progress(float(probability))

    # -----------------------------------
    # Detailed frame results
    # -----------------------------------

    st.divider()

    with st.expander("Detailed Frame Results"):

        frame_table = pd.DataFrame([
            {
                "Frame": frame["frame_number"],
                "Prediction": frame["prediction"],
                "Time (s)": round(
                    frame["timestamp"], 2
                ),
                "Faces": frame["face_count"],
                "Fake score (%)": (
                    round(frame["fake_score"] * 100, 2)
                    if frame["fake_score"] is not None
                    else None
                )
            }
            for frame in result["frame_results"]
        ])

        st.dataframe(
            frame_table,
            use_container_width=True
        )

        st.download_button(
            "Download Frame Analysis CSV",
            data=frame_table.to_csv(index=False),
            file_name="video_analysis.csv",
            mime="text/csv"
        )

    st.caption(
        "Video scores are aggregated frame-level "
        "model outputs, not calibrated probabilities "
        "of manipulation. Audio and temporal "
        "consistency are not analyzed."
    )

if detection_mode == "Image Detection":

    render_image_detection()

else:

    render_video_detection()

st.divider()
st.caption(
    "Experimental deepfake detection system. "
    "Model predictions are not definitive proof "
    "of image authenticity."
)
