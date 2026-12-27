"""Streamlit web app: Image Deepfake Detection.

Run with:  streamlit run app.py
"""
import os
import sys

import streamlit as st
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from classifier import DeepfakeClassifier  # noqa: E402
from pipeline import analyze_image, draw_boxes  # noqa: E402

MODELS = [
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/Deep-Fake-Detector-v2-Model",
]

st.set_page_config(page_title="Deepfake Detector", page_icon="🎭")
st.title("🎭 Deepfake Detector (Image)")
st.write("Upload a photo. The app finds faces, crops them and asks a pre-trained model "
         "whether each face looks **Real** or **AI-Manipulated**.")

model_id = st.sidebar.selectbox("Model", MODELS)
st.sidebar.caption("The first run downloads the model (a few hundred MB). "
                   "Predictions are probabilities from a pre-trained model, not proof.")


@st.cache_resource(show_spinner="Loading model...")
def load_classifier(name):
    return DeepfakeClassifier(name)


uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded is not None:
    # Handle invalid / corrupted files
    try:
        image = Image.open(uploaded)
        image.load()
    except (UnidentifiedImageError, OSError):
        st.error("This file is not a valid image. Please upload a JPG, PNG or WEBP file.")
        st.stop()

    st.subheader("Uploaded image")
    st.image(image)

    classifier = load_classifier(model_id)
    with st.spinner("Detecting faces and classifying..."):
        analysis = analyze_image(image, classifier)

    # Handle no face detected
    if analysis["verdict"] is None:
        st.warning("No face was detected in this image. Try a clearer, front-facing photo "
                   "where the face is large enough.")
        st.stop()

    st.subheader("Result")
    if analysis["verdict"] == "AI-Manipulated":
        st.error("Overall: **AI-Manipulated** (at least one face is more likely fake than real)")
    else:
        st.success("Overall: **Real** (no face was flagged as fake)")

    st.image(draw_boxes(image, analysis), caption="Detected faces with predictions")

    # Handle multiple faces: show each one
    st.subheader(f"Faces found: {len(analysis['faces'])}")
    for i, f in enumerate(analysis["faces"], start=1):
        r = f["result"]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(f["crop"], caption=f"Face #{i}")
        with col2:
            st.markdown(f"**Prediction: {'AI-Manipulated' if r['label'] == 'Fake' else 'Real'}**")
            st.write(f"Real: {r['real'] * 100:.2f}%")
            st.progress(r["real"])
            st.write(f"Fake: {r['fake'] * 100:.2f}%")
            st.progress(r["fake"])
            st.caption(f"Face detection confidence: {f['detection_score']:.2f}")
