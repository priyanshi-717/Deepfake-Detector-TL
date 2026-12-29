"""
Deepfake Detection Web App (Week 4 — Cloud-Hardened Ensemble & Video Screening)
Run locally with: streamlit run app.py
"""

import logging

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
            font-size: 1.5rem;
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
# Process-level CPU thread guard & bounded MediaPipe loader
# ---------------------------------------------------------------------------
@st.cache_resource(max_entries=1)
def _configure_cpu_threads() -> bool:
    try:
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
    except Exception:
        logging.warning("Could not configure CPU thread limits", exc_info=True)
    return True


@st.cache_resource(max_entries=1, show_spinner="Loading face detector...")
def load_face_extractor(min_confidence: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence)


_configure_cpu_threads()


# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Analysis Settings")

    mode, primary_model_key, crop_padding = render_detection_controls()

    st.divider()
    with st.expander("Advanced Face Detection", expanded=False):
        min_face_conf = st.slider(
            "Min Face Detection Confidence",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

    st.divider()
    st.caption(
        "Note: Pre-trained detectors are probabilistic screening tools—not definitive proof. "
        "Smartphone computational photography (HDR/denoising) and social-media compression "
        "can cause false positives on real photos."
    )


# ---------------------------------------------------------------------------
# Main Header & Tabs
# ---------------------------------------------------------------------------
st.title("🕵️ Deepfake Detection — Image & Video Analyzer")
st.write(
    "Detect faces with **MediaPipe** and run a **Calibrated 3-Model Dual-Scale Ensemble** "
    "(Tamarillo @ 0.40 + SigLIP2 @ 0.10 + corrected ViT-v2 @ 0.10) or **Social-Media Check**."
)

try:
    extractor = load_face_extractor(min_face_conf)
except Exception:
    logging.exception("Face detector initialization failed")
    st.error("Face detector could not initialize. Please refresh and retry shortly.")
    st.stop()

tab_image, tab_video = st.tabs(["Image Analyzer", "Video Analyzer — Frame-Level Screening"])

with tab_image:
    render_image_tab(
        extractor,
        min_face_conf,
        mode,
        primary_model_key,
        crop_padding,
    )

with tab_video:
    render_week3b_video(extractor)