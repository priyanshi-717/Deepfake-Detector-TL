import sys
import streamlit as st
from PIL import Image
from streamlit_paste_button import paste_image_button

sys.path.append("src")
from pipeline import analyze
from face_extractor import create_detector
from classifier_community import load_model

@st.cache_resource
def load_everything():
    return create_detector(), load_model()

st.title("Deepfake Image Detector")
st.caption("Model: buildborderless/CommunityForensics-DeepfakeDet-ViT")
source = st.radio("Choose input", ["Upload", "Paste"], horizontal=True)
image = None

if source == "Upload":
    file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
    if file:
        try:
            image = Image.open(file)
            image.load()
        except Exception:
            st.error("This file is not a valid image.")
            st.stop()
else:
    pasted = paste_image_button("📋 Paste from clipboard")
    image = pasted.image_data   # None until something is pasted

if image is not None:
    st.image(image, caption="Input image")

    with st.spinner("Analyzing..."):
        detector, model = load_everything()
        results = analyze(image, detector, model)

    if not results:
        st.warning("No face detected. Try a clearer, closer photo.")

    for i, r in enumerate(results, start=1):
        st.subheader(f"Face {i}")
        st.image(r["face"], width=224)
        real, fake = r["scores"]["Real"], r["scores"]["Fake"]
        st.write("**Prediction:**", "Real" if real >= fake else "AI-Manipulated")
        st.write(f"Real: {real:.1%} | AI-Manipulated: {fake:.1%}")

    st.caption("Experimental model: predictions can be wrong.")