import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.classifier import DEFAULT_MODEL_ID, classify_face, load_classifier
from src.extract_faces import create_detector, crop_faces_from_frame

st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️", layout="centered")

st.title("🕵️ Deepfake Detector")
st.write(
    "Upload a photo to extract faces with MediaPipe and classify them as "
    "**Real** or **AI-Manipulated** using a pre-trained Vision Transformer."
)
st.caption(f"Model: `{DEFAULT_MODEL_ID}`")


@st.cache_resource
def get_models():
    detector = create_detector(min_confidence=0.5)
    classifier = load_classifier(DEFAULT_MODEL_ID)
    return detector, classifier


with st.spinner("Loading face detector and deepfake model..."):
    detector, classifier = get_models()

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("Invalid or corrupted image file. Please upload a valid JPG, PNG, or WEBP image.")
        st.stop()

    rgb_array = np.array(pil_image)
    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)

    st.image(pil_image, caption="Uploaded Image", width="stretch")

    with st.spinner("Detecting faces and analyzing..."):
        faces = crop_faces_from_frame(bgr_image, detector, padding=0.3)

    if not faces:
        st.warning("No faces detected in this image. Try a clearer, front-facing photo.")
    else:
        st.subheader(f"Detected {len(faces)} Face(s)")
        for idx, face_bgr in enumerate(faces, start=1):
            result = classify_face(face_bgr, classifier)
            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(face_rgb, caption=f"Face #{idx}", width="stretch")
            with col2:
                label = result["label"]
                conf_pct = result["confidence"] * 100

                if label == "AI-Manipulated":
                    st.error(f"**Prediction: AI-Manipulated ({conf_pct:.1f}%)**")
                else:
                    st.success(f"**Prediction: Real ({conf_pct:.1f}%)**")

                st.progress(result["confidence"])

                real_score = result["scores"].get("Real", 0.0) * 100
                fake_score = result["scores"].get("AI-Manipulated", 0.0) * 100
                st.write(f"**Real:** {real_score:.1f}% &nbsp;|&nbsp; **AI-Manipulated:** {fake_score:.1f}%")

                with st.expander("View raw logits"):
                    st.write(result["raw_logits"])