"""Dark forensic UI for image analysis, explainable specialist breakdown, and video entry."""
from __future__ import annotations

import hashlib
import io
import logging

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from .detector import (
    MODEL_REGISTRY,
    PRODUCTION_MODELS,
    RECOMMENDED_PADDING,
    ModelPool,
    NoFaceError,
    extract_image_faces,
    run_calibrated_ensemble,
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
    return ModelPool(device="cpu")


def load_detector(model_key: str):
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
        st.sidebar.caption(
            "Combines Tamarillo @ 0.40 (modern GenAI / compression-aware) with "
            "SigLIP2 & corrected ViT-v2 @ 0.10 (fine facial artifacts)."
        )
        return mode, "tamarillo-small", 0.40

    if mode == GUARD_MODE:
        st.sidebar.caption(
            "Tamarillo @ 0.40 padding. Alternative screening opinion when compression "
            "artifacts are suspected; lower sensitivity to legacy face-swaps."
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


def _render_specialist_bars(per_model: dict) -> None:
    """Render color-coded horizontal score bars for each ensemble specialist."""
    specs = [
        ("tamarillo-small", "Tamarillo Small", "0.40 wide crop"),
        ("siglip2", "SigLIP2", "0.10 tight crop"),
        ("vit-v2", "ViT-v2 (Corrected)", "0.10 tight crop"),
    ]
    rows_html = []
    for key, title, crop_note in specs:
        score = float(per_model[key]["fake_prob"])
        pct = min(max(score * 100.0, 0.0), 100.0)
        weight = ENSEMBLE_WEIGHTS[key] * 100.0
        if score >= 0.65:
            bar_color, tag_bg, tag_fg, tag_txt = "#F43F5E", "rgba(244,63,94,0.16)", "#FDA4AF", "Fake"
        elif score <= 0.35:
            bar_color, tag_bg, tag_fg, tag_txt = "#10B981", "rgba(16,185,129,0.16)", "#6EE7B7", "Real"
        else:
            bar_color, tag_bg, tag_fg, tag_txt = "#F59E0B", "rgba(245,158,11,0.16)", "#FCD34D", "Uncertain"

        rows_html.append(
            f"""
            <div style="margin-bottom:0.85rem;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.3rem;gap:0.5rem;">
                <div>
                  <span style="font-weight:600;font-size:0.9rem;color:#F1F5F9;">{title}</span>
                  <span style="font-size:0.78rem;color:#94A3B8;margin-left:0.35rem;">{crop_note} · {weight:.0f}% wt</span>
                </div>
                <div style="display:flex;align-items:center;gap:0.45rem;">
                  <span style="font-family:'JetBrains Mono',monospace;font-size:0.86rem;font-weight:600;color:#F8FAFC;">{pct:.1f}%</span>
                  <span style="font-size:0.72rem;font-weight:600;padding:0.12rem 0.48rem;border-radius:999px;background:{tag_bg};color:{tag_fg};">{tag_txt}</span>
                </div>
              </div>
              <div style="width:100%;height:8px;border-radius:999px;background:#1E293B;overflow:hidden;">
                <div style="width:{pct:.1f}%;height:100%;border-radius:999px;background:{bar_color};transition:width 0.3s ease;"></div>
              </div>
            </div>
            """
        )
    st.html("".join(rows_html))


def _render_image_empty_state() -> None:
    """Purposeful landing strip shown before an image is uploaded."""
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("##### :material/hub: 1. Dual-Scale Ensemble")
            st.caption(
                "Extracts the primary face at **40% wide** and **10% tight** margins, "
                "combining three complementary vision transformers via Platt-calibrated logits."
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### :material/compare: 2. Disagreement Guard")
            st.caption(
                "When Tamarillo strongly favors Real while SigLIP2 flags Fake, the panel "
                "automatically surfaces the compression-resistant Tamarillo score with zero rerun."
            )
    with c3:
        with st.container(border=True):
            st.markdown("##### :material/verified: 3. Honest Abstention")
            st.caption(
                "Scores between **7.3% and 76.4%** abstain as *Uncertain* rather than guessing "
                "on noisy webcams, heavy WhatsApp recompression, or localized partial edits."
            )


def render_ensemble_summary(result: dict) -> None:
    """Explainable ensemble result panel with bordered KPIs and color-coded specialist bars."""
    verdict = result["verdict"]
    p = result["calibrated_fake_prob"]

    if p >= THRESHOLDS["high_thresh"]:
        st.error(f"**Verdict:** {verdict}", icon=":material/gpp_bad:")
    elif p <= THRESHOLDS["low_thresh"]:
        st.success(f"**Verdict:** {verdict}", icon=":material/gpp_good:")
    else:
        st.warning(f"**Verdict:** {verdict}", icon=":material/gpp_maybe:")

    scores = [row["fake_prob"] for row in result["per_model"].values()]
    spread = max(scores) - min(scores)

    fake_col, real_col, spread_col = st.columns(3, gap="small")
    fake_col.metric("Calibrated Fake", f"{p:.1%}", border=True)
    real_col.metric("Calibrated Real", f"{1.0 - p:.1%}", border=True)
    spread_col.metric(
        "Specialist Spread",
        f"{spread:.1%}",
        border=True,
        help="Max minus min specialist fake score (heuristic disagreement indicator).",
    )

    if result["disagreement_warning"]:
        with st.container(border=True):
            st.warning(result["disagreement_warning"], icon=":material/warning:")
            guard_score = result["per_model"]["tamarillo-small"]["fake_prob"]
            st.metric(
                "Tamarillo-Only Alternative Score (Zero Rerun)",
                f"{guard_score:.1%}",
                border=True,
            )
            st.caption(
                "Retrieved directly from this ensemble run. Less sensitive to JPEG/social-media "
                "compression, but lower sensitivity to conventional face-swap manipulations."
            )

    st.markdown("##### Specialist Breakdown")
    _render_specialist_bars(result["per_model"])

    st.caption(
        "Platt calibration was fitted on benchmark preprocessing; calibration under dual-scale "
        "adaptive cropping requires independent validation. Model scores are screening signals, not proof."
    )


def _small_crop(crop: Image.Image, max_size: tuple[int, int] = (360, 360)) -> Image.Image:
    preview = crop.copy()
    preview.thumbnail(max_size)
    return preview


def _annotate_selected_face(image: Image.Image, selected_face: dict) -> Image.Image:
    annotated_rgb = FaceExtractor.draw_boxes(np.asarray(image), [selected_face])
    return _small_crop(Image.fromarray(annotated_rgb), max_size=(540, 540))


def render_image_tab(
    extractor,
    min_face_conf: float,
    mode: str,
    model_key: str,
    crop_padding: float,
) -> None:
    """Framed forensic Tab 1 with bounded inputs, stage progress, and visual evidence."""
    with st.container(border=True):
        up_col, act_col = st.columns([3, 1.3], gap="medium", vertical_alignment="bottom")
        with up_col:
            upload = st.file_uploader(
                "Upload a portrait or photo for face-level analysis",
                type=["jpg", "jpeg", "png", "webp"],
                key="week3b_image_upload",
            )
        with act_col:
            analyze = st.button(
                "Analyze Image",
                type="primary",
                icon=":material/search:",
                width="stretch",
                disabled=upload is None,
                key="week3b_image_analyze",
            )
            st.caption("≤ 8 MB · ≤ 12 MP · JPG/PNG/WebP")

    if upload is None:
        st.session_state.pop(_STATE, None)
        _render_image_empty_state()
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
            img_w, img_h = source.size
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        logging.exception("Failed to decode uploaded image")
        st.error("Unable to read image. Please upload a valid JPG, PNG, or WebP file.")
        return

    if analyze:
        st.session_state.pop(_STATE, None)
        status_box = st.empty()
        try:
            if mode == ENSEMBLE_MODE:
                def on_stage(msg: str) -> None:
                    status_box.info(msg, icon=":material/hourglass_top:")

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
                status_box.info("Detecting face…", icon=":material/hourglass_top:")
                faces = extract_image_faces(image, extractor, crop_padding, min_face_conf)
                if not faces:
                    raise NoFaceError("No qualifying face detected.")
                status_box.info(
                    f"Running {MODEL_REGISTRY[model_key]['name']}…",
                    icon=":material/hourglass_top:",
                )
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
            st.warning(str(exc), icon=":material/face_retouching_off:")
            return
        except Exception:
            status_box.empty()
            logging.exception("Image analysis failed")
            st.error("Analysis could not be completed. Please retry with a smaller image.")
            return

    if saved is None:
        left, right = st.columns([1.2, 2], gap="medium")
        with left:
            with st.container(border=True):
                st.markdown("##### Uploaded Preview")
                st.image(_small_crop(image, (420, 420)), width="stretch")
                st.caption(f"{upload.name} · {img_w}×{img_h} px · {len(data) / 1024:.0f} KB")
        with right:
            with st.container(border=True):
                st.markdown("##### Ready to Screen")
                st.info(
                    f"Click **Analyze Image** above to run **{mode}** on this photo.",
                    icon=":material/play_circle:",
                )
                st.caption(
                    "First-time model loads on CPU take a few seconds while checkpoints initialize "
                    "sequentially inside the memory-bounded ModelPool."
                )
        return

    result = saved["result"]
    sel = result["selected_face"]
    n_faces = result["num_faces_detected"]

    evidence_col, verdict_col = st.columns([1.15, 1.55], gap="medium")

    with evidence_col:
        with st.container(border=True):
            st.markdown("##### :material/center_focus_strong: Visual Evidence")
            st.markdown(
                f":green-badge[:material/face: {n_faces} face{'s' if n_faces != 1 else ''} detected] "
                f":blue-badge[Primary conf {sel['confidence']:.1%}]"
            )
            st.image(result["annotated_image"], caption="Primary analyzed face (bounding box)", width="stretch")

            st.markdown("**Model Input Crops**")
            if mode == ENSEMBLE_MODE:
                wide, tight = st.columns(2, gap="small")
                wide.image(result["wide_crop_040"], caption="Wide · 0.40 (Tamarillo)", width="stretch")
                tight.image(result["tight_crop_010"], caption="Tight · 0.10 (SigLIP2 & ViT-v2)", width="stretch")
            else:
                st.image(result["crop"], caption=f"Face crop · padding {crop_padding:.2f}", width=220)

    with verdict_col:
        with st.container(border=True):
            st.markdown("##### :material/analytics: Forensic Assessment")
            if mode == ENSEMBLE_MODE:
                render_ensemble_summary(result)
            else:
                p = float(result["fake_prob"])
                verdict = single_model_verdict(p)
                if p >= 0.65:
                    st.error(f"**Verdict:** {verdict}", icon=":material/gpp_bad:")
                elif p <= 0.35:
                    st.success(f"**Verdict:** {verdict}", icon=":material/gpp_good:")
                else:
                    st.warning(f"**Verdict:** {verdict}", icon=":material/gpp_maybe:")

                fake, real = st.columns(2, gap="small")
                fake.metric("Fake Score", f"{p:.1%}", border=True)
                real.metric("Real Score", f"{1.0 - p:.1%}", border=True)

                bar_color = "#F43F5E" if p >= 0.65 else "#10B981" if p <= 0.35 else "#F59E0B"
                st.html(
                    f"""
                    <div style="margin:0.5rem 0 0.75rem 0;">
                      <div style="width:100%;height:10px;border-radius:999px;background:#1E293B;overflow:hidden;">
                        <div style="width:{min(max(p*100,0),100):.1f}%;height:100%;border-radius:999px;background:{bar_color};"></div>
                      </div>
                    </div>
                    """
                )
                if mode == GUARD_MODE:
                    st.caption(
                        "Uncalibrated Tamarillo screening score (35% / 65% cutoffs). "
                        "Useful as an alternative check under compression, but not a standalone authenticity guarantee."
                    )
                else:
                    st.caption("Uncalibrated single-model score using 35% / 65% screening cutoffs.")


def render_week3b_video(extractor) -> None:
    from .video_ui import render_video_tab

    render_video_tab(extractor, load_detector("tamarillo-small"), 0.40)