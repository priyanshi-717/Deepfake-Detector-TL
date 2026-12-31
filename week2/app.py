import streamlit as st
from PIL import Image, ImageDraw, UnidentifiedImageError

from pipeline import analyze_image, load_classifier, load_face_detector

st.set_page_config(page_title="Deepfake Image Detector", layout="wide")
st.title("Deepfake Image Detector")
st.caption("Upload a photo. We find the face(s), then a pre-trained model scores each face as Real or Fake.")

st.sidebar.header("Settings")
min_score = st.sidebar.slider(
    "Face detection confidence", 0.5, 0.95, 0.75, 0.05,
    help="Higher = fewer false faces (hands, objects) but real faces may be missed.",
)


@st.cache_resource  # load the models once, not on every click
def load_models():
    detector = load_face_detector()
    processor, model = load_classifier()
    return detector, processor, model


detector, processor, model = load_models()

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
if uploaded is None:
    st.info("Upload a JPG or PNG image to begin.")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except (UnidentifiedImageError, OSError):
    st.error("This file could not be read as an image. Please upload a valid JPG or PNG.")
    st.stop()

with st.spinner("Analyzing..."):
    image, results = analyze_image(image, detector, processor, model, min_score=min_score)

annotated = image.copy()
draw = ImageDraw.Draw(annotated)
for i, r in enumerate(results, 1):
    draw.rectangle(r["box"], outline="lime", width=max(3, image.width // 300))
    draw.text((r["box"][0] + 4, r["box"][1] + 4), f"Face {i}", fill="lime")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Uploaded image")
    st.image(image)
with col2:
    st.subheader("Detected face(s)")
    st.image(annotated)

if not results:
    st.warning("No face detected. Try a clearer, closer photo, or lower the detection confidence in the sidebar.")
    st.stop()

st.subheader(f"Results: {len(results)} face(s)")
for i, r in enumerate(results, 1):
    c1, c2 = st.columns([1, 3])
    c1.image(r["crop"], caption=f"Face {i}")
    verdict = "Real" if r["prediction"] == "Real" else "AI-Manipulated"
    c2.markdown(f"### {verdict}")
    w_px, h_px = r["crop"].size
    c2.caption(f"Face detection confidence: {r['det_score']:.0%} | crop size: {w_px}x{h_px}px")
    if min(w_px, h_px) < 100:
        c2.warning("Small, low-resolution face: this prediction may be unreliable.")
    for name in ("Real", "Fake"):
        p = r["scores"][name]
        c2.write(f"{name}: {p:.1%}")
        c2.progress(p)

st.caption(
    "These scores come from a pre-trained model and can be wrong, especially on image "
    "types it was not trained on. Treat them as a signal, not proof."
)
