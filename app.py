"""Week 2 MVP: Streamlit Image Deepfake Detector Web App."""

import io
import cv2
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.models import DEFAULT_MODEL_ID, DeepfakeClassifier
from src.pipeline import analyze_image


st.set_page_config(page_title="Deepfake Image Detector", layout="wide")


@st.cache_resource(show_spinner="Loading pre-trained deepfake detector...")
def load_classifier(model_id: str = DEFAULT_MODEL_ID) -> DeepfakeClassifier:
    """Load and cache the Hugging Face classifier once per app session."""
    return DeepfakeClassifier(model_id=model_id)


def decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    """Safely decode an uploaded file into a BGR NumPy array."""
    try:
        raw_bytes = uploaded_file.read()
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def main() -> None:
    st.title("Deepfake Image Detector (MVP)")
    st.write(
        "Upload an image to detect faces, crop them with a 25% margin, and predict "
        "whether the media appears **Real** or **AI-Manipulated**."
    )

    with st.sidebar:
        st.header("Settings")
        min_conf = st.slider("Face detection confidence", 0.3, 0.95, 0.6, 0.05)
        st.markdown("---")
        st.caption(
            f"**Model:** `{DEFAULT_MODEL_ID}`\n\n"
            "Note: Model output is a probability score, not definitive proof."
        )

    uploaded_file = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png", "webp"]
    )
    if uploaded_file is None:
        st.info("Upload a `.jpg`, `.jpeg`, `.png`, or `.webp` image to get started.")
        return

    image_bgr = decode_uploaded_image(uploaded_file)
    if image_bgr is None:
        st.error("Invalid or corrupted image file. Please upload a valid image.")
        return

    classifier = load_classifier()
    with st.spinner("Detecting faces and running classification..."):
        result = analyze_image(image_bgr, classifier, min_confidence=min_conf)

    if result["status"] == "no_face":
        st.warning(result["message"])
        st.image(result["annotated_rgb"], caption="Uploaded Image (No face detected)", use_container_width=True)
        return

    if result["status"] != "ok":
        st.error(result["message"])
        return

    col_img, col_verdict = st.columns([3, 2])
    with col_img:
        st.image(
            result["annotated_rgb"],
            caption=f"Detected {len(result['faces'])} face(s)",
            use_container_width=True,
        )

    with col_verdict:
        verdict = result["overall_verdict"]
        p_fake = result["overall_p_fake"]
        p_real = 1.0 - p_fake

        st.subheader("Overall Verdict")
        if verdict == "AI-Manipulated":
            st.error(f"**{verdict}** (AI-Manipulated score: {p_fake:.1%})")
        elif verdict == "Uncertain":
            st.warning(f"**{verdict}** (AI-Manipulated score: {p_fake:.1%})")
        else:
            st.success(f"**{verdict}** (Real score: {p_real:.1%})")

        st.write(f"**Real:** {p_real:.2%} | **AI-Manipulated:** {p_fake:.2%}")
        st.progress(min(max(p_fake, 0.0), 1.0))

    st.subheader("Per-Face Analysis")
    cols = st.columns(min(4, len(result["faces"])))
    for i, face in enumerate(result["faces"]):
        with cols[i % len(cols)]:
            st.image(face["face_rgb"], caption=f"Face #{i + 1}", use_container_width=True)
            st.write(f"**Verdict:** {face['verdict']}")
            st.write(f"Real: `{face['p_real']:.2%}`")
            st.write(f"Fake: `{face['p_fake']:.2%}`")


if __name__ == "__main__":
    main()
