"""Compact Week 3B controls, explainable evidence panel, and video tab entry."""
from __future__ import annotations

import hashlib
import io
import logging

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from .detector import (
    MODEL_REGISTRY, PRODUCTION_MODELS, RECOMMENDED_PADDING, ModelPool, NoFaceError,
    extract_image_faces, run_calibrated_ensemble,
)
from .detector_config import ENSEMBLE_WEIGHTS, THRESHOLDS
from .face_extractor import FaceExtractor

ENSEMBLE_MODE = "Calibrated 3-Model Ensemble (Recommended)"
GUARD_MODE = "Social-Media Check (Tamarillo Only)"
CUSTOM_MODE = "Single Model (Custom)"
_STATE = "week3b_image_result"
_MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB
_MAX_IMAGE_PIXELS = 12_000_000      # 12 MP


@st.cache_resource(max_entries=1)
def get_model_pool() -> ModelPool:
    # One process-wide resource, one active classifier per process.
    return ModelPool(device="cpu")


def load_detector(model_key: str):
    # Weightless proxy; checkpoint loads only on predict_face().
    return get_model_pool().loader(model_key)


def single_model_verdict(p: float) -> str:
    if p >= 0.65:
        return "Likely AI-Manipulated / Fake"
    if p <= 0.35:
        return "Likely Real"
    return "Uncertain — Manual Review Recommended"


def render_detection_controls() -> tuple[str, str, float]:
    """Render sidebar widgets; return mode, individual model key, and padding."""
    mode = st.sidebar.radio(
        "Detection Mode",
        [ENSEMBLE_MODE, GUARD_MODE, CUSTOM_MODE],
        key="week3b_detection_mode",
    )
    if mode == ENSEMBLE_MODE:
        st.sidebar.caption("Dual-scale crops: Tamarillo 40%; SigLIP2 & ViT-v2 10%.")
        st.sidebar.caption(
            f"Calibrated thresholds: ≤ {THRESHOLDS['low_thresh']:.1%} Real · "
            f"≥ {THRESHOLDS['high_thresh']:.1%} Fake."
        )
        return mode, "tamarillo-small", 0.40

    if mode == GUARD_MODE:
        st.sidebar.caption(
            "Tamarillo · 40% padding. Alternative screening opinion when compression "
            "artifacts are suspected. Strong on modern synthetic imagery in our benchmark, "
            "but limited sensitivity to conventional face-swap manipulations."
        )
        return mode, "tamarillo-small", 0.40

    model_key = st.sidebar.selectbox(
        "Model",
        list(PRODUCTION_MODELS),
        format_func=lambda key: MODEL_REGISTRY[key]["name"],
        key="week3b_custom_model",
    )
    padding = st.sidebar.slider(
        "Crop Padding",
        0.0,
        0.60,
        value=float(RECOMMENDED_PADDING.get(model_key, 0.10)),
        step=0.05,
        key=f"week3b_padding_{model_key}",
    )
    return mode, model_key, padding


def render_ensemble_summary(result: dict) -> None:
    """Explainable ensemble result panel with score bars, spread, and zero-rerun check."""
    verdict = result["verdict"]
    p = result["calibrated_fake_prob"]
    if p >= THRESHOLDS["high_thresh"]:
        st.error(verdict)
    elif p <= THRESHOLDS["low_thresh"]:
        st.success(verdict)
    else:
        st.warning(verdict)

    fake_col, real_col, spread_col = st.columns(3, gap="small")
    fake_col.metric("Calibrated Fake", f"{p:.1%}")
    real_col.metric("Calibrated Real", f"{1.0 - p:.1%}")

    scores = [row["fake_prob"] for row in result["per_model"].values()]
    spread = max(scores) - min(scores)
    spread_col.metric(
        "Specialist Spread",
        f"{spread:.1%}",
        help="Difference between highest and lowest specialist fake score (heuristic disagreement indicator).",
    )

    if result["disagreement_warning"]:
        st.warning(result["disagreement_warning"])
        guard_score = result["per_model"]["tamarillo-small"]["fake_prob"]
        st.metric("Tamarillo-only fake score (alternative screening)", f"{guard_score:.1%}")
        st.caption(
            "Retrieved directly from the ensemble run (no extra inference). "
            "May be less sensitive to compression artifacts, but has lower sensitivity "
            "to conventional face-swap manipulations."
        )

    labels = {
        "tamarillo-small": "Tamarillo @ 0.40",
        "siglip2": "SigLIP2 @ 0.10",
        "vit-v2": "ViT-v2 Corrected @ 0.10",
    }
    st.markdown("**Specialist Breakdown**")
    for key, label in labels.items():
        score = float(result["per_model"][key]["fake_prob"])
        weight = ENSEMBLE_WEIGHTS[key]
        st.markdown(f"**{label}** · `{score:.1%}` fake · Weight `{weight:.0%}`")
        st.progress(min(max(score, 0.0), 1.0))

    st.caption(
        "Platt calibration was fitted on the benchmark preprocessing; "
        "calibration under dual-scale adaptive cropping requires independent validation. "
        "Model evidence is a screening signal, not proof."
    )


def _small_crop(crop: Image.Image, max_size: tuple[int, int] = (360, 360)) -> Image.Image:
    preview = crop.copy()
    preview.thumbnail(max_size)
    return preview


def _annotate_selected_face(image: Image.Image, selected_face: dict) -> Image.Image:
    annotated_rgb = FaceExtractor.draw_boxes(np.asarray(image), [selected_face])
    return _small_crop(Image.fromarray(annotated_rgb), max_size=(480, 480))


def render_image_tab(
    extractor,
    min_face_conf: float,
    mode: str,
    model_key: str,
    crop_padding: float,
) -> None:
    """Compact Tab 1 with bounded inputs, stage progress, and explainable crops."""
    controls, preview = st.columns([3, 2], gap="small")
    with controls:
        upload = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png", "webp"],
            key="week3b_image_upload",
        )
        st.caption("Limits: ≤ 8 MB, ≤ 12 megapixels (JPG, PNG, WebP).")
        analyze = st.button(
            "Analyze Image",
            type="primary",
            width="stretch",
            disabled=upload is None,
            key="week3b_image_analyze",
        )

    if upload is None:
        st.session_state.pop(_STATE, None)
        return

    data = upload.getvalue()
    if len(data) > _MAX_IMAGE_BYTES:
        st.error("Image exceeds the 8 MB upload limit. Please upload a smaller file.")
        return

    signature = (
        hashlib.sha256(data).hexdigest(),
        mode,
        model_key,
        float(crop_padding),
        float(min_face_conf),
    )
    saved = st.session_state.get(_STATE)
    if saved is not None and saved["signature"] != signature:
        st.session_state.pop(_STATE, None)
        saved = None

    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > _MAX_IMAGE_PIXELS:
                st.error("Image exceeds the 12-megapixel limit. Please resize and retry.")
                return
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        logging.exception("Failed to decode uploaded image")
        st.error("Unable to read image. Please upload a valid JPG, PNG, or WebP file.")
        return

    if saved is not None and "annotated_image" in saved["result"]:
        sel = saved["result"]["selected_face"]
        n_faces = saved["result"]["num_faces_detected"]
        preview.image(
            saved["result"]["annotated_image"],
            caption=f"Analyzed face ({n_faces} detected · conf {sel['confidence']:.1%})",
            width=240,
        )
    else:
        preview.image(_small_crop(image), caption="Uploaded image", width=220)

    if analyze:
        st.session_state.pop(_STATE, None)
        status_box = st.empty()
        try:
            if mode == ENSEMBLE_MODE:
                def on_stage(msg: str) -> None:
                    status_box.info(f"⏳ {msg}")

                result = run_calibrated_ensemble(
                    image,
                    extractor,
                    min_face_conf,
                    detector_loader=load_detector,
                    low_ram=True,
                    progress_callback=on_stage,
                )
                for field in ("wide_crop_040", "tight_crop_010"):
                    result[field] = _small_crop(result[field])
                result["annotated_image"] = _annotate_selected_face(image, result["selected_face"])
            else:
                status_box.info("⏳ Detecting face…")
                faces = extract_image_faces(image, extractor, crop_padding, min_face_conf)
                if not faces:
                    raise NoFaceError("No qualifying face detected.")
                status_box.info(f"⏳ Running {MODEL_REGISTRY[model_key]['name']}…")
                result = load_detector(model_key).predict_face(faces[0]["crop"])
                result["crop"] = _small_crop(faces[0]["crop"])
                result["selected_face"] = {
                    "bbox": faces[0]["bbox"],
                    "confidence": faces[0]["confidence"],
                }
                result["num_faces_detected"] = len(faces)
                result["annotated_image"] = _annotate_selected_face(image, result["selected_face"])

            status_box.empty()
            saved = {"signature": signature, "result": result}
            st.session_state[_STATE] = saved
            st.rerun()
        except NoFaceError as exc:
            status_box.empty()
            st.warning(str(exc))
            return
        except Exception:
            status_box.empty()
            logging.exception("Image analysis failed")
            st.error("Analysis could not be completed. Please retry with a smaller image.")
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
            st.image(result["crop"], caption=f"Face · padding {crop_padding:.2f}", width=200)
    with stats:
        if mode == ENSEMBLE_MODE:
            render_ensemble_summary(result)
        else:
            p = result["fake_prob"]
            verdict = single_model_verdict(p)
            (st.error if p >= 0.65 else st.success if p <= 0.35 else st.warning)(verdict)
            fake, real = st.columns(2)
            fake.metric("Fake score", f"{p:.1%}")
            real.metric("Real score", f"{1.0 - p:.1%}")
            if mode == GUARD_MODE:
                st.caption(
                    "Uncalibrated Tamarillo screening score (35% / 65% thresholds). "
                    "Useful as an alternative opinion under compression, but not a standalone authenticity check."
                )
            else:
                st.caption("Uncalibrated single-model score using 35% / 65% verdict thresholds.")


def render_week3b_video(extractor) -> None:
    from .video_ui import render_video_tab

    st.caption(
        "Frame-level screening using Tamarillo (40% padding) optimized for CPU inference. "
        "Strong on modern synthetic imagery in our image benchmark, but limited sensitivity "
        "to traditional face-swap manipulations."
    )
    render_video_tab(extractor, load_detector("tamarillo-small"), 0.40)