"""
Deepfake Detection Web App (Week 2 MVP — Image Analyzer)
Run locally with: streamlit run app.py
"""

import time

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from src.detector import MODEL_REGISTRY, DeepfakeDetector
from src.face_extractor import FaceExtractor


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
        /* Reduce unnecessary page margins */
        .block-container {
            padding-top: 3rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
            max-width: 100%;
        }

        /* Compact confidence metric values */
        [data-testid="stMetricValue"] {
            font-size: 1.6rem;
            font-weight: 600;
        }

        /* Compact metric labels */
        [data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
        }

        /* Reduce vertical spacing */
        [data-testid="stVerticalBlock"] {
            gap: 0.65rem;
        }

        /* Compact alert banners */
        [data-testid="stAlertContainer"] {
            padding: 0.6rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------------------------
# Cached model loaders (loaded once in memory, reused across clicks)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MediaPipe face detector...")
def load_face_extractor(min_confidence: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence)


@st.cache_resource(show_spinner="Loading pre-trained deepfake classifier...")
def load_detector(model_key: str) -> DeepfakeDetector:
    return DeepfakeDetector(model_key=model_key)


def get_verdict(fake_prob: float) -> tuple[str, str]:
    """
    Convert a raw Fake probability (0.0–1.0) into a 3-tier human-readable verdict.
    Using an 'Uncertain' middle zone avoids overclaiming on borderline cases.
    """
    if fake_prob >= 0.65:
        return "Likely AI-Manipulated / Fake", "error"
    if fake_prob <= 0.35:
        return "Likely Real", "success"
    return "Uncertain — Manual Review Recommended", "warning"


def render_prediction_card(pred: dict) -> None:
    """Compact prediction card optimized for side-by-side comparison."""

    verdict_text, level = get_verdict(pred["fake_prob"])

    st.markdown(f"**Model:** `{pred['model_name']}`")

    if level == "error":
        st.error("**Likely AI-Manipulated / Fake**")
    elif level == "success":
        st.success("**Likely Real**")
    else:
        st.warning("**Uncertain — Manual Review**")

    col_r, col_f = st.columns(2, gap="small")

    with col_r:
        st.metric(
            "Real Confidence",
            f"{pred['real_prob'] * 100:.2f}%"
        )

    with col_f:
        st.metric(
            "Fake Confidence",
            f"{pred['fake_prob'] * 100:.2f}%"
        )

    st.caption("Suspicion Meter")

    st.progress(
        float(np.clip(pred["fake_prob"], 0.0, 1.0))
    )


# ---------------------------------------------------------------------------
# Sidebar settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Analysis Settings")

    model_options = list(MODEL_REGISTRY.keys())
    primary_model_key = st.selectbox(
        "Primary Classifier Model",
        options=model_options,
        format_func=lambda k: MODEL_REGISTRY[k]["name"],
        index=0,
    )

    compare_dual = st.toggle(
        "Compare Two Models Side-by-Side",
        value=False,
        help="Runs two different detectors on each face to check cross-model agreement.",
    )

    secondary_model_key = None
    if compare_dual:
        other_options = [k for k in model_options if k != primary_model_key]
        secondary_model_key = st.selectbox(
            "Comparison Model",
            options=other_options,
            format_func=lambda k: MODEL_REGISTRY[k]["name"],
            index=0,
        )

    st.divider()
    st.subheader("Face Detection Controls")

    min_face_conf = st.slider(
        "Min Face Detection Confidence",
        min_value=0.20,
        max_value=0.90,
        value=0.50,
        step=0.05,
    )

    crop_padding = st.slider(
        "Face Crop Padding",
        min_value=0.00,
        max_value=0.40,
        value=0.10,
        step=0.05,
        help="Extra margin around the face so jawline & hairline blending artifacts stay visible.",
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
    "Upload a photo to detect faces with **MediaPipe** and classify each cropped face "
    "using pre-trained **HuggingFace Vision Transformer (ViT)** models."
)

tab_image, tab_video = st.tabs(["Image Analyzer", "Video Analyzer (Week 3)"])


# ---------------------------------------------------------------------------
# Tab 1: Image Analyzer (Week 2 Core MVP)
# ---------------------------------------------------------------------------
with tab_image:
    uploaded_file = st.file_uploader(
        "Upload an image (.jpg, .jpeg, .png, .webp)",
        type=["jpg", "jpeg", "png", "webp"],
    )

    if uploaded_file is None:
        st.info("Upload a face image above to start analysis.")
    else:
        # Fix phone rotation metadata (EXIF) and ensure 3-channel RGB
        pil_image = ImageOps.exif_transpose(Image.open(uploaded_file)).convert("RGB")
        image_rgb = np.array(pil_image)

        extractor = load_face_extractor(min_face_conf)
        faces = extractor.extract_faces_from_image(image_rgb, padding=crop_padding)

        if not faces:
            st.warning(
                "No faces were detected in this image. Try lowering the "
                "'Min Face Detection Confidence' slider in the sidebar."
            )
            st.image(pil_image, caption="Uploaded Image (0 faces detected)", width="stretch")
        else:
            annotated_rgb = extractor.draw_boxes(image_rgb, faces)

                        # Wider classification results panel
            col_left, col_right = st.columns(
                [1, 2.5],
                gap="medium"
            )

            # -------------------------------------------------------
            # Left panel: Original image with detected faces
            # -------------------------------------------------------
            with col_left:
                st.subheader(f"Detected Faces ({len(faces)})")

                st.image(
                    annotated_rgb,
                    caption="MediaPipe face detections",
                    width="stretch",
                )

            # -------------------------------------------------------
            # Right panel: Classification results
            # -------------------------------------------------------
            with col_right:
                st.subheader("Classification Results")

                primary_detector = load_detector(primary_model_key)

                secondary_detector = None

                if compare_dual and secondary_model_key is not None:
                    secondary_detector = load_detector(
                        secondary_model_key
                    )

                for idx, face in enumerate(faces, start=1):

                    with st.container(border=True):

                        # Compact face information header
                        face_img_col, face_info_col = st.columns(
                            [1, 6],
                            gap="small",
                            vertical_alignment="center"
                        )

                        with face_img_col:
                            st.image(
                                face["crop"],
                                width="stretch"
                            )

                        with face_info_col:
                            st.markdown(f"### Face #{idx}")

                            st.caption(
                                f"Face detection confidence: "
                                f"{face['confidence'] * 100:.1f}%"
                            )

                        # Primary model inference
                        t0 = time.perf_counter()

                        pred_primary = primary_detector.predict_face(
                            face["crop"]
                        )

                        elapsed = time.perf_counter() - t0

                        # Dual model comparison
                        if secondary_detector is not None:

                            t1 = time.perf_counter()

                            pred_secondary = secondary_detector.predict_face(
                                face["crop"]
                            )

                            elapsed2 = time.perf_counter() - t1

                            # Display both models horizontally
                            model_col1, model_col2 = st.columns(
                                2,
                                gap="medium"
                            )

                            with model_col1:
                                render_prediction_card(pred_primary)

                                st.caption(
                                    f"⏱ {elapsed:.2f}s | "
                                    f"{primary_detector.device}"
                                )

                            with model_col2:
                                render_prediction_card(pred_secondary)

                                st.caption(
                                    f"⏱ {elapsed2:.2f}s | "
                                    f"{secondary_detector.device}"
                                )

                            # Model agreement check
                            if (
                                pred_primary["label"]
                                == pred_secondary["label"]
                            ):
                                st.info(
                                    f"**Model Consensus:** Both models "
                                    f"lean **{pred_primary['label']}**."
                                )
                            else:
                                st.warning(
                                    "**Model Disagreement:** "
                                    "The two detectors disagree. "
                                    "Treat this result with extra caution."
                                )

                        # Single model mode
                        else:
                            render_prediction_card(pred_primary)

                            st.caption(
                                f"⏱ Inference time: {elapsed:.2f}s | "
                                f"{primary_detector.device}"
                            )


# ---------------------------------------------------------------------------
# Tab 2: Video Analyzer Placeholder (Coming Next in Week 3)
# ---------------------------------------------------------------------------
with tab_video:
    from src.video_ui import render_video_tab
    render_video_tab(load_face_extractor(min_face_conf), load_detector(primary_model_key), crop_padding, get_verdict)
    st.info(
        "Video frame-by-frame analysis, suspicion timeline chart, and Top 3 Most Suspicious "
        "Faces will be enabled in Week 3!"
    )