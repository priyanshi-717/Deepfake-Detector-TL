"""Compact Week 3B controls and image UI; existing video_ui stays unchanged."""
from __future__ import annotations

import hashlib
import io
import streamlit as st
from PIL import Image, ImageOps

from .detector import (
    MODEL_REGISTRY, RECOMMENDED_PADDING, ModelPool, NoFaceError,
    extract_image_faces, run_calibrated_ensemble,
)
from .detector_config import THRESHOLDS

ENSEMBLE_MODE = "Calibrated 3-Model Ensemble (Recommended)"
GUARD_MODE = "WhatsApp / Social-Media Guard (Fast, Low-FPR)"
CUSTOM_MODE = "Single Model (Custom)"
_STATE = "week3b_image_result"


@st.cache_resource(max_entries=1)
def get_model_pool() -> ModelPool:
    # One process-wide resource, one set of actual weights at a time.
    return ModelPool(device="cpu")


def load_detector(model_key: str):
    # Stable, weightless proxy. The model is loaded only on predict_face().
    return get_model_pool().loader(model_key)


def single_model_verdict(p: float) -> str:
    if p >= 0.65:
        return "Likely AI-Manipulated / Fake"
    if p <= 0.35:
        return "Likely Real"
    return "Uncertain — Manual Review Recommended"


def render_detection_controls() -> tuple[str, str, float]:
    """Render sidebar widgets; return mode, individual model key, and padding."""
    mode = st.sidebar.radio("Detection Mode", [ENSEMBLE_MODE, GUARD_MODE, CUSTOM_MODE],
                            key="week3b_detection_mode")
    if mode == ENSEMBLE_MODE:
        st.sidebar.caption("Adaptive crops: Tamarillo 40%; SigLIP2 and ViT-v2 10%.")
        st.sidebar.caption(f"Image verdict thresholds: {THRESHOLDS['low_thresh']:.1%} / {THRESHOLDS['high_thresh']:.1%}.")
        return mode, "tamarillo-small", 0.40
    if mode == GUARD_MODE:
        st.sidebar.caption("Tamarillo · 40% padding. Benchmark JPEG FPR was 0% at a 50% cutoff; real-world FPR may differ.")
        return mode, "tamarillo-small", 0.40

    def model_label(key: str) -> str:
        spec = MODEL_REGISTRY[key]
        return spec["name"] + (" — Experimental / Legacy" if spec["legacy"] else "")

    model_key = st.sidebar.selectbox("Model", list(MODEL_REGISTRY), format_func=model_label,
                                     key="week3b_custom_model")
    padding = st.sidebar.slider("Crop Padding", 0.0, 0.60,
        value=float(RECOMMENDED_PADDING.get(model_key, .10)), step=.05,
        key=f"week3b_padding_{model_key}")
    return mode, model_key, padding


def render_ensemble_summary(result: dict) -> None:
    """Reusable result panel for a custom existing Tab 1 layout."""
    verdict = result["verdict"]
    p = result["calibrated_fake_prob"]
    if p >= THRESHOLDS["high_thresh"]:
        st.error(verdict)
    elif p <= THRESHOLDS["low_thresh"]:
        st.success(verdict)
    else:
        st.warning(verdict)
    fake_col, real_col = st.columns(2, gap="small")
    fake_col.metric("Calibrated Fake", f"{p:.1%}")
    real_col.metric("Calibrated Real", f"{1.0-p:.1%}")
    if result["disagreement_warning"]:
        st.warning(result["disagreement_warning"])
    labels = {
        "tamarillo-small": "Tamarillo @ 0.40",
        "siglip2": "SigLIP2 @ 0.10",
        "vit-v2": "ViT-v2 Corrected @ 0.10",
    }
    st.markdown("**Specialist scores**")
    for key, label in labels.items():
        score = result["per_model"][key]["fake_prob"]
        name_col, score_col = st.columns([3, 1], gap="small")
        name_col.write(label)
        score_col.markdown(f"**{score:.1%} fake**")
    st.caption("Calibrated image score; model evidence is not proof. Adaptive crop performance requires independent validation.")


def _small_crop(crop: Image.Image) -> Image.Image:
    preview = crop.copy()
    preview.thumbnail((360, 360))
    return preview


def render_image_tab(extractor, min_face_conf: float, mode: str, model_key: str,
                     crop_padding: float) -> None:
    """Optional self-contained compact Tab 1; use reusable summary in custom layouts."""
    controls, preview = st.columns([3, 2], gap="small")
    with controls:
        upload = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"],
                                  key="week3b_image_upload")
        analyze = st.button("Analyze Image", type="primary", width="stretch",
                            disabled=upload is None, key="week3b_image_analyze")
    if upload is None:
        st.session_state.pop(_STATE, None)
        return
    data = upload.getvalue()
    signature = (hashlib.sha256(data).hexdigest(), mode, model_key, float(crop_padding), float(min_face_conf))
    saved = st.session_state.get(_STATE)
    if saved is not None and saved["signature"] != signature:
        st.session_state.pop(_STATE, None)
        saved = None
    try:
        with Image.open(io.BytesIO(data)) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        st.error(f"Unable to read image: {exc}")
        return
    preview.image(_small_crop(image), caption="Uploaded image", width=220)

    if analyze:
        st.session_state.pop(_STATE, None)
        try:
            with st.spinner("Analyzing face…"):
                if mode == ENSEMBLE_MODE:
                    result = run_calibrated_ensemble(image, extractor, min_face_conf,
                                                    detector_loader=load_detector, low_ram=True)
                    for field in ("wide_crop_040", "tight_crop_010"):
                        result[field] = _small_crop(result[field])
                else:
                    faces = extract_image_faces(image, extractor, crop_padding, min_face_conf)
                    if not faces:
                        raise NoFaceError("No qualifying face detected.")
                    result = load_detector(model_key).predict_face(faces[0]["crop"])
                    result["crop"] = _small_crop(faces[0]["crop"])
            saved = {"signature": signature, "result": result}
            st.session_state[_STATE] = saved
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
            return
    if saved is None:
        st.info("Click Analyze Image to run the selected mode.")
        return

    result = saved["result"]
    crops, stats = st.columns([2, 3], gap="medium")
    with crops:
        if mode == ENSEMBLE_MODE:
            wide, tight = st.columns(2, gap="small")
            wide.image(result["wide_crop_040"], caption="Wide · 0.40", width="stretch")
            tight.image(result["tight_crop_010"], caption="Tight · 0.10", width="stretch")
        else:
            st.image(result["crop"], caption=f"Face · padding {crop_padding:.2f}", width=180)
    with stats:
        if mode == ENSEMBLE_MODE:
            render_ensemble_summary(result)
        else:
            p = result["fake_prob"]
            verdict = single_model_verdict(p)
            (st.error if p >= .65 else st.success if p <= .35 else st.warning)(verdict)
            fake, real = st.columns(2)
            fake.metric("Fake score", f"{p:.1%}")
            real.metric("Real score", f"{1.0-p:.1%}")
            st.caption("Single-model scores use the existing 35% / 65% verdict thresholds.")


def render_week3b_video(extractor, get_verdict_fn) -> None:
    from .video_ui import render_video_tab
    st.caption(
        "Video: Tamarillo at 0.40 padding. Image ensemble thresholds do not apply; "
        "video uses temporal averaging and peak alerts."
    )
    render_video_tab(extractor, load_detector("tamarillo-small"), 0.40, get_verdict_fn)
