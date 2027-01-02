import os
import tempfile

import cv2
import numpy as np
import streamlit as st

from src.face_crop import create_detector, crop_faces
from src.detector import load_model, predict, fake_probability
from src.extract_frames import sample_frames

st.set_page_config(page_title="Deepfake Detector",
                   page_icon="🕵️", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700&family=Exo+2:wght@300;400;600&display=swap');

.stApp {
    background-color: #182341;
    background-image:
        radial-gradient(rgba(230, 226, 216, 0.07) 1px, transparent 1.5px),
        linear-gradient(160deg, #141c33 0%, #1c2a4a 50%, #27385e 100%);
    background-size: 24px 24px, 100% 100%;
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: rgba(20, 28, 51, 0.92);
    border-right: 1px solid rgba(142, 197, 192, 0.15);
}
.stApp p, .stApp li, .stApp label,
.stApp [data-testid="stMarkdownContainer"] {
    font-family: 'Exo 2', sans-serif;
    color: #E6E2D8;
}
h1, h2, h3 {
    font-family: 'Orbitron', sans-serif !important;
    color: #E6E2D8 !important;
    text-align: center;
    letter-spacing: 1.5px;
}
.subtitle {
    text-align: center;
    opacity: 0.75;
    margin-top: -0.6rem;
    margin-bottom: 1.5rem;
}
.fun-line {
    color: #8EC5C0;
    font-style: italic;
    text-align: center;
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def get_face_detector():
    return create_detector()


@st.cache_resource
def get_deepfake_model():
    return load_model()


def verdict(fake_p, low=0.4, high=0.6):
    """Turn a fake probability into a verdict, with an uncertain zone in the middle."""
    if fake_p >= high:
        return "Likely FAKE"
    if fake_p <= low:
        return "Likely REAL"
    return "UNCERTAIN"


def show_verdict(fake_p):
    """Show the coloured verdict box, a big probability number and a bar."""
    result = verdict(fake_p)
    if result == "Likely FAKE":
        st.error(result)
    elif result == "Likely REAL":
        st.success(result)
    else:
        st.warning(f"{result}: the model is not confident either way")
    st.metric("Fake probability", f"{fake_p:.1%}")
    st.progress(fake_p)


def sidebar():
    with st.sidebar:
        st.markdown("## How it works")
        st.markdown("<p class='fun-line'>Faces can lie. Pixels usually don't.</p>",
                    unsafe_allow_html=True)
        st.markdown(
            "**1. Find the face**  \n"
            "MediaPipe spots every face in your photo, or in frames sampled from your video.\n\n"
            "**2. Crop and prepare**  \n"
            "Each face is cropped into a square with a little margin and resized to 224×224.\n\n"
            "**3. Look for AI traces**  \n"
            "A Vision Transformer, fine-tuned on 4,000 real and fake faces, scores how likely "
            "each face is to be AI-made.\n\n"
            "**4. Give a verdict**  \n"
            "≤ 40% → likely real · ≥ 60% → likely fake · in between → uncertain. "
            "For videos, the frame scores are averaged."
        )
        st.divider()
        st.markdown(
            "**Honest limits**  \n"
            "About 73% accurate on a real-world test set, and it misses many fakes from "
            "newer AI generators. Treat results as a hint, not proof."
        )
        st.markdown(
            "**Privacy**  \n"
            "Uploads are processed in memory and are not stored."
        )
        st.markdown(
            "[My model on Hugging Face](https://huggingface.co/drishyabhandula/deepfake-detector-vit-v1)")


def analyse_image(uploaded, detector, processor, model):
    file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
    image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image_bgr is None:
        st.error("Could not read this image. Please upload a JPG or PNG.")
        return

    left, centre, right = st.columns([1, 3, 1])
    with centre:
        st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB),
                 caption="Uploaded image")

    with st.spinner("Looking for faces..."):
        faces = crop_faces(image_bgr, detector, verbose=False)
    if not faces:
        st.warning("No face found. Try a clearer, front-facing photo.")
        return

    st.subheader(f"Found {len(faces)} face(s)")
    for i, face in enumerate(faces):
        scores = predict(face, processor, model)
        fake_p = fake_probability(scores)
        with st.container(border=True):
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                         caption=f"Face {i + 1}")
            with col2:
                show_verdict(fake_p)
                with st.expander("All scores"):
                    st.write(scores)


def analyse_video(uploaded, num_frames, detector, processor, model):
    # OpenCV can only open videos from a file path, so save the upload to a temporary file
    suffix = os.path.splitext(uploaded.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = tmp.name
    try:
        frames = sample_frames(tmp_path, num_frames)
    finally:
        os.remove(tmp_path)

    if not frames:
        st.error("Could not read this video. Try an MP4 file.")
        return

    fake_scores = []
    faces_found = []
    bar = st.progress(0.0, text="Analysing frames...")
    for i, frame in enumerate(frames):
        faces = crop_faces(frame, detector, verbose=False)
        if faces:
            fake_p = fake_probability(predict(faces[0], processor, model))
            fake_scores.append(fake_p)
            faces_found.append((faces[0], i, fake_p))
        bar.progress((i + 1) / len(frames),
                     text=f"Analysed frame {i + 1}/{len(frames)}")
    bar.empty()

    if not fake_scores:
        st.warning("No face found in any of the sampled frames.")
        return

    average = float(np.mean(fake_scores))
    leaning_fake = sum(1 for p in fake_scores if p >= 0.5)

    st.subheader("Video verdict")
    with st.container(border=True):
        show_verdict(average)
        st.write(f"Face found in {len(fake_scores)} of {len(frames)} sampled frames. "
                 f"Frames leaning fake: {leaning_fake} of {len(fake_scores)}.")

    st.subheader("Frame by frame")
    with st.container(border=True):
        st.line_chart({"fake probability": fake_scores})
        cols = st.columns(5)
        for j, (face, frame_idx, p) in enumerate(faces_found):
            with cols[j % 5]:
                st.image(cv2.cvtColor(face, cv2.COLOR_BGR2RGB),
                         caption=f"frame {frame_idx}: {p:.0%}")


sidebar()

st.title("Deepfake Detector")
st.markdown("<p class='subtitle'>Real face or AI fake? Upload a photo or a short video and find out.</p>",
            unsafe_allow_html=True)

detector = get_face_detector()
processor, model = get_deepfake_model()

tab_image, tab_video = st.tabs(["Image", "Video"])

with tab_image:
    uploaded_image = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png"], key="image")
    if uploaded_image is not None:
        analyse_image(uploaded_image, detector, processor, model)

with tab_video:
    uploaded_video = st.file_uploader("Choose a short video (under a minute works best)",
                                      type=["mp4", "mov", "avi"], key="video")
    num_frames = st.slider("Number of frames to analyse",
                           min_value=5, max_value=30, value=10)
    if uploaded_video is not None:
        analyse_video(uploaded_video, num_frames, detector, processor, model)
