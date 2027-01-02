import streamlit as st
from PIL import Image, ImageOps
from detector import load_models, predict_image

st.set_page_config(page_title="Deepfake Detector", layout="wide")
st.title("Deepfake Image Detector")
st.write("Upload a photo. Every face is found with MTCNN and checked by two detectors: my fine-tuned ViT and CommunityForensics.")


@st.cache_resource(show_spinner="Loading the models (first time only)...")
def get_models():
    return load_models()


models = get_models()

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "webp"])
if uploaded is None:
    st.stop()

try:
    img = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
except Exception:
    st.error("This file couldn't be read as an image. Please upload a JPG, PNG or WEBP photo.")
    st.stop()

img.thumbnail((1600, 1600))
st.image(img, caption=f"Uploaded image ({img.width} x {img.height})", width=500)

with st.spinner("Finding faces and checking them..."):
    results = predict_image(img, models)

if not results:
    st.warning("No face was found in this image, so nothing was checked. Try a photo where a face is clearly visible.")
    st.stop()

st.subheader(f"{len(results)} face(s) found")
cols = st.columns(min(len(results), 4))
for i, r in enumerate(results):
    with cols[i % len(cols)]:
        st.image(r["face"], caption=f"Face {i + 1}", width=200)
        if r["verdict"] == "Fake":
            st.error("AI-Manipulated")
        else:
            st.success("Real")
        st.write(f"Real: {r['real']:.1%} | AI-Manipulated: {r['fake']:.1%}")
        st.caption(f"Own ViT P(fake) {r['own_fake']:.3f}, CommunityForensics P(fake) {r['cf_fake']:.3f}")

st.caption("A face is called AI-Manipulated if either detector gives it a fake score of 50% or more. These are model estimates, not proof.")
