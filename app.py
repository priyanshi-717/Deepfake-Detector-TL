"""Week 2: image deepfake detector web app.

Run from the project root:
    streamlit run app.py
"""
import sys
from pathlib import Path

import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))     # lets us import our own files from src/

st.set_page_config(page_title="Deepfake Detector", layout="wide")
st.title("Deepfake Detector")
st.write("Upload a photo. Every face in it is checked separately.")
upload = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp", "bmp"])

# PyTorch and Transformers take a while to import the first time, so we import them
# only after the page is drawn. Python remembers imports, so later clicks are instant.
with st.spinner("Starting up (only slow the first time)..."):
    from detector import CROP_MARGIN, MIN_FACE, analyse_image, load_classifier, read_image
    from face_pipeline import load_detector


@st.cache_resource(show_spinner="Loading the models (only the first time)...")
def load_models():
    """Load both models once. Streamlit reruns this file on every click, so we cache them."""
    return load_detector(), load_classifier()


def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


face_detector, classifier = load_models()

# ---------- Sidebar: what is behind the app ----------

with st.sidebar:
    st.header("How it works")
    st.markdown(
        "1. MediaPipe BlazeFace finds every face.\n"
        f"2. Each face is cut out as a square, {1 + CROP_MARGIN:.1f} times the size of the face box.\n"
        f"3. **{classifier.name}**, a Vision Transformer, gives a Real and a Fake score.\n"
        f"4. A Fake score of {classifier.not_sure[1]:.0%} or more means AI-Manipulated, "
        f"and below {classifier.not_sure[0]:.0%} means Real.\n"
        f"5. Scores in between, and faces smaller than {MIN_FACE} pixels, are marked Not sure."
    )
    st.warning(
        "The model can be wrong, especially on new kinds of fakes and on webcam pictures. "
        "Treat the result as a hint, not proof."
    )

# ---------- Main page ----------

if upload is None:
    st.stop()                                     # nothing to do until a file arrives

try:
    image = read_image(upload)
except ValueError:
    st.error("This file could not be opened as an image. Please upload a JPG, PNG, WEBP or BMP photo.")
    st.stop()

with st.spinner("Looking for faces..."):
    result = analyse_image(image, face_detector, classifier)
faces = result["faces"]

left, right = st.columns(2)
left.subheader("Uploaded image")
left.image(to_rgb(image))
right.subheader(f"Faces found: {len(faces)}")
right.image(to_rgb(result["boxed"]))

if not faces:
    st.warning(
        "No face was found, so there is nothing to check. "
        "Try a photo where the face is larger, well lit and facing the camera."
    )
    st.stop()

labels = [face["label"] for face in faces]
st.subheader("Results")
st.write(f"{labels.count('Real')} face(s) look real, {labels.count('AI-Manipulated')} look "
         f"AI-manipulated, {labels.count('Not sure')} not sure.")

per_row = 3
for start in range(0, len(faces), per_row):
    columns = st.columns(per_row)
    for number, (column, face) in enumerate(zip(columns, faces[start:start + per_row]), start + 1):
        with column.container(border=True):
            st.image(face["crop"], caption=f"Face {number}")
            text = f"**{face['label']}**  \n{face['confidence']:.1%} confident"   # two spaces + \n = new line
            if face["label"] == "Real":
                st.success(text)
            elif face["label"] == "Not sure":
                st.warning(f"**Not sure**  \n{face['reason']}")
            else:
                st.error(text)
            st.progress(face["real"], text=f"Real: {face['real']:.1%}")
            st.progress(face["fake"], text=f"Fake: {face['fake']:.1%}")
