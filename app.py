"""Deepfake Detector: Streamlit app for images and short videos."""
import os
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from detector.aggregate import METHODS, aggregate
from detector.face import draw_boxes
from detector.pipeline import DeepfakePipeline

MAX_IMAGE_SIDE = 1600
MAX_VIDEO_MB = 50
MODEL_CHOICES = ["dima806", "ashish_vit", "prithiv_v2"]

st.set_page_config(page_title="Deepfake Detector", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_pipeline(model_key: str) -> DeepfakePipeline:
    return DeepfakePipeline(model_key)


def load_image(file) -> np.ndarray:
    img = Image.open(file).convert("RGB")
    img.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    return np.array(img)


def show_verdict(score: float, threshold: float) -> None:
    text = f"score {score:.2f} (threshold {threshold:.2f})"
    if score >= threshold:
        st.error(f"Likely AI-manipulated: {text}")
    else:
        st.success(f"Likely real: {text}")


st.title("Deepfake Detector")
st.caption(
    "Research prototype. Scores come from a pre-trained baseline model and are not calibrated "
    "probabilities. In my evaluation these models are strong on the data they were trained on "
    "but unreliable on other images. Not a forensic tool."
)

with st.sidebar:
    st.header("Settings")
    model_key = st.selectbox("Model", MODEL_CHOICES, index=0)
    threshold = st.slider("Fake threshold", 0.05, 0.95, 0.5, 0.05)
    n_frames = st.slider("Frames to sample (video)", 8, 32, 16, 4)
    method = st.selectbox("Aggregation (video)", METHODS, index=0)

pipe = load_pipeline(model_key)
tab_img, tab_vid = st.tabs(["Image", "Video"])

with tab_img:
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"], key="img")
    if up:
        rgb = load_image(up)
        with st.spinner("Analyzing..."):
            faces = pipe.analyze_image(rgb)
        if not faces:
            st.warning("No face detected. Try a clearer, front-facing photo.")
            st.image(rgb, use_container_width=True)
        else:
            labels = [f"{f.p_fake:.2f}" for f in faces]
            st.image(draw_boxes(rgb, faces, labels), use_container_width=True,
                     caption=f"{len(faces)} face(s) found")
            cols = st.columns(min(len(faces), 4))
            for i, f in enumerate(faces):
                with cols[i % len(cols)]:
                    st.image(f.crop, caption=f"Face {i + 1}: crop fed to the model",
                             use_container_width=True)
                    show_verdict(f.p_fake, threshold)

with tab_vid:
    up = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi", "mkv", "webm"],
                          key="vid")
    if up:
        if up.size > MAX_VIDEO_MB * 1024 * 1024:
            st.error(f"Video is larger than {MAX_VIDEO_MB} MB. Please upload a shorter clip.")
        else:
            suffix = os.path.splitext(up.name)[1] or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(up.getbuffer())
                path = tmp.name
            results = []
            try:
                with st.spinner("Sampling frames and analyzing faces..."):
                    results, fps = pipe.analyze_video(path, n_frames)
            except ValueError as e:
                st.error(str(e))
            finally:
                os.remove(path)

            scored = [(r.index, r.faces[0]) for r in results if r.faces]
            if results and not scored:
                st.warning("No face found in any sampled frame.")
            elif scored:
                df = pd.DataFrame({"frame": [i for i, _ in scored],
                                   "score": [f.p_fake for _, f in scored]})
                video_score = aggregate(df["score"], method)
                st.subheader("Video verdict")
                show_verdict(video_score, threshold)
                st.caption(f"{len(scored)} of {len(results)} sampled frames contained a face. "
                           f"Aggregation: {method}.")
                st.subheader("Score over time")
                st.line_chart(df.set_index("frame")["score"])
                st.subheader("Most suspicious frames")
                top = df.nlargest(3, "score")
                cols = st.columns(len(top))
                crops = dict(scored)
                for col, (_, row) in zip(cols, top.iterrows()):
                    with col:
                        st.image(crops[int(row["frame"])].crop,
                                 caption=f"frame {int(row['frame'])}: {row['score']:.2f}",
                                 use_container_width=True)
