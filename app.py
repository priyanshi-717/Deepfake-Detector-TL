"""
Deepfake Detection Web App (Week 4 — Dark Forensic UI + Cloud-Hardened Pipeline)
Run locally with: streamlit run app.py
"""

import logging

import streamlit as st

from src.detector_config import ENSEMBLE_WEIGHTS, THRESHOLDS
from src.face_extractor import FaceExtractor
from src.week3b_ui import (
    render_detection_controls,
    render_image_tab,
    render_week3b_video,
)


# ---------------------------------------------------------------------------
# Page configuration & minimal dark layout polish
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Deepfake Forensics — Image & Video Screening",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.html(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1360px;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.8rem;
            letter-spacing: 0.02em;
            color: #94A3B8;
        }
        [data-testid="stTabs"] button[role="tab"] {
            font-weight: 600;
            font-size: 0.95rem;
            padding-top: 0.55rem;
            padding-bottom: 0.55rem;
        }
        .df-hero-sub {
            color: #94A3B8;
            font-size: 0.96rem;
            margin-top: -0.35rem;
            margin-bottom: 0.55rem;
            line-height: 1.5;
        }
    </style>
    """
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


@st.cache_resource(max_entries=1, show_spinner="Loading MediaPipe face detector…")
def load_face_extractor(min_confidence: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence)


_configure_cpu_threads()


# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/tune: Analysis Settings")

    mode, primary_model_key, crop_padding = render_detection_controls()

    st.divider()
    with st.expander("Advanced Face Detection", icon=":material/face:", expanded=False):
        min_face_conf = st.slider(
            "Min Face Detection Confidence",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

    with st.container(border=True):
        st.markdown("**Pipeline Specs**")
        st.caption(
            f"**Weights:** Tamarillo {ENSEMBLE_WEIGHTS['tamarillo-small']:.0%} · "
            f"SigLIP2 {ENSEMBLE_WEIGHTS['siglip2']:.0%} · "
            f"ViT-v2 {ENSEMBLE_WEIGHTS['vit-v2']:.0%}\n\n"
            f"**Calibrated Bands:** ≤ {THRESHOLDS['low_thresh']:.1%} Real · "
            f"≥ {THRESHOLDS['high_thresh']:.1%} Fake\n\n"
            "**Cloud Runtime:** CPU · Sequential ModelPool (~1.19 GB peak RSS)"
        )

    st.caption(
        "Pre-trained detectors provide probabilistic screening signals, not proof. "
        "Smartphone HDR/denoising and social-media recompression can trigger false positives."
    )


# ---------------------------------------------------------------------------
# Main Hero Header & Tabs
# ---------------------------------------------------------------------------
st.markdown("## :material/verified_user: Deepfake Detection — Image & Video Screening")
st.html(
    '<div class="df-hero-sub">'
    "Face-level forensic screening powered by <strong>MediaPipe BlazeFace</strong>, "
    "a <strong>Platt-calibrated 3-model dual-scale ensemble</strong>, and "
    "<strong>frame-level video screening</strong>."
    "</div>"
)
st.markdown(
    ":primary-badge[:material/layers: Dual-Scale 0.40 / 0.10] "
    ":violet-badge[:material/monitoring: Platt-Calibrated Ensemble] "
    ":green-badge[:material/memory: Sequential CPU Pool] "
    ":gray-badge[:material/policy: Abstention-Aware]"
)

try:
    extractor = load_face_extractor(min_face_conf)
except Exception:
    logging.exception("Face detector initialization failed")
    st.error("Face detector could not initialize. Please refresh and retry shortly.")
    st.stop()

tab_image, tab_video = st.tabs(
    [
        ":material/image_search: Image Analyzer",
        ":material/videocam: Video Analyzer — Frame-Level Screening",
    ]
)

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