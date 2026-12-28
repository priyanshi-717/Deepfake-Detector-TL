import cv2
import numpy as np
import streamlit as st

from src.classifier import MODEL_NAME
from src.pipeline import analyze_image

MAX_MB = 10

st.set_page_config(page_title="Deepfake Detector")
st.title("Deepfake Detector")
st.caption(f"Model: {MODEL_NAME}. A model's estimate, not proof: it can be wrong in both directions.")

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if file:
    if file.size > MAX_MB * 1024 * 1024:
        st.error(f"File is larger than {MAX_MB} MB.")
        st.stop()
    image = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("This file could not be read as an image.")
        st.stop()
    st.image(image, channels="BGR", caption="Uploaded image")

    try:
        with st.spinner("Detecting faces and classifying..."):
            results = analyze_image(image)
    except RuntimeError as e:
        st.error(f"Analysis failed: {e}")
        st.stop()
    if not results:
        st.warning("No face found. Try a clearer, front-facing image.")
        st.stop()

    marked = image.copy()
    for i, r in enumerate(results, 1):
        x, y, w, h = r["box"]
        cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(marked, str(i), (x, max(y - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    st.image(marked, channels="BGR", caption="Detected faces")

    st.subheader(f"{len(results)} face(s) analysed")
    for i, r in enumerate(results, 1):
        left, right = st.columns([1, 2])
        left.image(r["face"], channels="BGR", caption=f"Face {i}")
        right.markdown(f"**{r['verdict']}**")
        right.write(f"Real: {r['Real']:.1%}")
        right.progress(float(r["Real"]))
        right.write(f"Fake: {r['Fake']:.1%}")
        right.progress(float(r["Fake"]))
