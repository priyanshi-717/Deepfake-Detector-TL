"""
Deepfake Detection Web App (Week 3B — Calibrated Dual-Scale Ensemble + Video)
Run locally with: streamlit run app.py
"""

import streamlit as st

from src.face_extractor import FaceExtractor
from src.week3b_ui import (
    render_detection_controls,
    render_image_tab,
    render_week3b_video,
)


# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Detector — Image & Video Analyzer",
    page_icon="🕵️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 3rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100%;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.6rem;
            font-weight: 600;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
        }
        [data-testid="stVerticalBlock"] {
            gap: 0.65rem;
        }
        [data-testid="stAlertContainer"] {
            padding: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached MediaPipe loader & shared tuple verdict helper (for Video Analyzer)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MediaPipe face detector...")
def load_face_extractor(min_confidence: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence)


def get_verdict(fake_prob: float) -> tuple[str, str]:
    """3-tier verdict tuple (label, level) for single-model and video modes."""
    if fake_prob >= 0.65:
        return "Likely AI-Manipulated / Fake", "error"
    if fake_prob <= 0.35:
        return "Likely Real", "success"
    return "Uncertain — Manual Review Recommended", "warning"


# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Analysis Settings")

    mode, primary_model_key, crop_padding = render_detection_controls()

    st.divider()
    st.subheader("Face Detection Controls")

    min_face_conf = st.slider(
        "Min Face Detection Confidence",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    st.divider()
    st.caption(
        "Note: Pre-trained detectors are probabilistic tools—not definitive proof. "
        "Smartphone computational photography (HDR/denoising) and WhatsApp/social-media "
        "compression can trigger false positives on real photos."
    )


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.title("🕵️ Deepfake Detection — Image & Video Analyzer")
st.write(
    "Detect faces with **MediaPipe** and run a **Calibrated 3-Model Dual-Scale Ensemble** "
    "(Tamarillo @ 0.40 + SigLIP2 @ 0.10 + corrected ViT-v2 @ 0.10) or **WhatsApp Guard** mode."
)

tab_image, tab_video = st.tabs(["Image Analyzer", "Video Analyzer"])

with tab_image:
    render_image_tab(
        load_face_extractor(min_face_conf),
        min_face_conf,
        mode,
        primary_model_key,
        crop_padding,
    )

with tab_video:
    render_week3b_video(load_face_extractor(min_face_conf), get_verdict)