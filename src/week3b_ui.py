"""Dark forensic UI for image analysis, explainable specialist breakdown, and video entry."""
from __future__ import annotations

import base64
import hashlib
import io
import inspect
from html import escape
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

ENSEMBLE_MODE = "Calibrated 3-Model Ensemble"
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


def guide(video=False, ensemble=True):
    """Decorative scan illustration and mode-specific instructions."""
    if video:
        art = "".join(
            f'<path d="M{x} {120-h}v{2*h}" stroke="#56e3cf" opacity=".75"/>'
            for x,h in zip(range(60,262,5),[6,11,18,9,12,25,37,18,33,22,9,4,15,30,54,68,39,23,13,6,10,21,17,8,11,27,48,31,20,15,9,4,11,21,29,14,5,10,15,7,4])
        )
        steps = [
            ("Sample the clip", "Choose 4–12 evenly spaced frames. Only the highest-confidence face per frame is scored."),
            ("Check the peaks", "A Fake Score of 75% or more triggers an alert, even with a low average."),
            ("Audit the frames", "Inspect the three highest scores and download the timeline as CSV."),
        ]
    else:
        art = """
        <g stroke="#63d9d0" stroke-width="1" fill="none" opacity=".8">
        <path d="M160 26L126 34 101 61 96 102 104 145 118 176 143 201 160 207
        177 201 202 176 216 145 224 102 219 61 194 34Z"/>
        <path id="fx-half" d="M160 26L137 58 101 61 122 82 96 102 115 118 104 145 133 148 118 176 140 169 143 201 160 185
        M126 34L137 58 122 82 149 95 137 58 160 64 M96 102L122 82 115 118 149 95 133 148 115 118
        M133 148L144 138 149 95 160 64 M133 148L140 169 160 163 144 138 160 144
        M140 169L160 173 160 185 M111 103L129 98 144 105 126 110Z"/>
        <path transform="translate(320 0) scale(-1 1)" d="M160 26L137 58 101 61 122 82 96 102 115 118 104 145 133 148 118 176 140 169 143 201 160 185
        M126 34L137 58 122 82 149 95 137 58 160 64 M96 102L122 82 115 118 149 95 133 148 115 118
        M133 148L144 138 149 95 160 64 M133 148L140 169 160 163 144 138 160 144
        M140 169L160 173 160 185 M111 103L129 98 144 105 126 110Z"/>
        <path d="M160 26V207M149 95H171M144 138H176" opacity=".5"/></g>
        <path d="M48 113H272" stroke="#7affec"/><path d="M48 109H272" stroke="#56e3cf" stroke-width="8" opacity=".1"/>
        """
        steps = [
            ("Locate the primary face", "BlazeFace marks the highest-confidence face in your photo."),
            ("Compare two crops", "Tamarillo uses a 40% margin. SigLIP2 and corrected ViT-v2 use 10%.")
            if ensemble else ("Inspect the crop", "Review the face region used by the selected classifier."),
            ("Review the evidence", "Compare specialist scores and check for disagreement before drawing conclusions.")
            if ensemble else ("Read the score", "Single-model scores are uncalibrated. Scores between 35% and 65% are uncertain."),
        ]
    rows = "".join(
        f'<div class="step"><em>{n:02}</em><div><strong>{title}</strong><small>{note}</small></div></div>'
        for n,(title,note) in enumerate(steps,1)
    )
    svg = f"""<svg viewBox="0 0 320 240" xmlns="http://www.w3.org/2000/svg">
    <path d="M75 50V25H100M220 25H245V50M75 185V210H100M220 210H245V185" fill="none" stroke="#6ef5dd" stroke-width="2"/>
    {art}</svg>"""
    encoded = base64.b64encode(svg.encode()).decode("ascii")
    st.html(f"""
    <div class="fx"><div class="guide"><div class="art" aria-hidden="true">
    <img alt="" src="data:image/svg+xml;base64,{encoded}"></div><div class="steps"><div class="k">How screening works</div>{rows}</div></div></div>""")


def assessment(verdict, tone, metrics, score=None, low=.35, high=.65):
    cells = "".join(f"<div><small>{escape(label)}</small><b>{escape(value)}</b></div>"
                    for label,value in metrics)
    scale = ""
    if score is not None:
        scale = f"""
        <div class="scale" style="background:linear-gradient(to right,var(--mint) {low:.4%},
        var(--gold) {low:.4%} {high:.4%},var(--pink) {high:.4%})"><i style="left:{score:.4%}"></i></div>
        <div class="row"><small>Real ≤ {low:.2%}</small><small>Uncertain</small><small>Fake ≥ {high:.2%}</small></div>"""
    st.html(f"""<div class="fx"><div class="decision {tone}">{escape(verdict)}</div>
    <div class="numbers">{cells}</div>{scale}</div>""")


def _render_specialist_bars(per_model):
    rows = []
    for key in PRODUCTION_MODELS:
        score = float(per_model[key]["fake_prob"])
        tone, tag = ("bad","Fake") if score >= .65 else ("good","Real") if score <= .35 else ("review","Uncertain")
        rows.append(f"""
        <div class="special {tone}"><div class="row">
        <strong>{escape(MODEL_REGISTRY[key]["name"])}</strong>
        <b style="color:var(--tone)">{score:.1%} · {tag}</b></div>
        <small>{RECOMMENDED_PADDING[key]:.2f} padding · {ENSEMBLE_WEIGHTS[key]:.0%} weight</small>
        <div class="track"><div style="width:{score:.3%}"></div></div></div>""")
    st.html('<div class="fx"><div class="k">Specialist breakdown · Fake Score</div>' + "".join(rows) + "</div>")


def render_ensemble_summary(result):
    p = result["calibrated_fake_prob"]
    low, high = THRESHOLDS["low_thresh"], THRESHOLDS["high_thresh"]
    scores = [row["fake_prob"] for row in result["per_model"].values()]
    tone = "bad" if p >= high else "good" if p <= low else "review"
    assessment(result["verdict"], tone, [
        ("Calibrated Fake", f"{p:.1%}"), ("Calibrated Real", f"{1-p:.1%}"),
        ("Specialist spread", f"{100*(max(scores)-min(scores)):.1f} pp"),
    ], p, low, high)
    if result["disagreement_warning"]:
        guard = result["per_model"]["tamarillo-small"]["fake_prob"]
        st.html(f"""
        <div class="fx"><div class="alert"><div class="row"><b>Strong disagreement</b>
        <b>Tamarillo-only Fake Score · {guard:.1%}</b></div>
        <small>Tamarillo favors Real while SigLIP2 favors Fake. Compression or a shift in image
        source may contribute. Review manually.</small>
        <small>This uncalibrated score comes from the same run, with no extra inference.
        Tamarillo has limited sensitivity to traditional face-swaps.</small></div></div>""")
    _render_specialist_bars(result["per_model"])
    st.caption("Spread is the highest minus lowest Fake Score in percentage points. "
               "Specialist labels use 35% and 65%. The ensemble combines weighted logits.")


def _ensemble(image, extractor, confidence, on_stage):
    """Support the original detector and the newer progress-enabled interface."""
    kwargs = dict(detector_loader=load_detector, low_ram=True)
    if "progress_callback" in inspect.signature(run_calibrated_ensemble).parameters:
        kwargs["progress_callback"] = on_stage
    on_stage("Checking the primary face and running three specialists…")
    result = run_calibrated_ensemble(image, extractor, confidence, **kwargs)
    if "selected_face" not in result or "num_faces_detected" not in result:
        # Older detectors select the highest-confidence tight crop.
        faces = extract_image_faces(image, extractor, .10, confidence)
        if not faces:
            raise NoFaceError("No qualifying face")
        result.setdefault("selected_face", faces[0])
        result.setdefault("num_faces_detected", len(faces))
    face = result["selected_face"]
    result["selected_face"] = {k: face[k] for k in ("confidence", "bbox")}
    return result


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
    with st.container(key="intake"):
        st.html('<div class="fx k">Image source</div>')
        up_col, act_col = st.columns([3, 1.3], gap="medium", vertical_alignment="center")
        with up_col:
            upload = st.file_uploader(
                "Upload a portrait or photo for face-level analysis",
                type=["jpg", "jpeg", "png", "webp"],
                key="week3b_image_upload", max_upload_size=8, label_visibility="collapsed",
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
        guide(ensemble=mode == ENSEMBLE_MODE)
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

    if saved is not None and not analyze:
        _render_result(saved["result"], mode, model_key, crop_padding)
        return

    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > _MAX_IMAGE_PIXELS:
                st.error("Image exceeds the 12-megapixel limit. Please resize and retry.")
                return
            img_w, img_h = source.size
            image = ImageOps.exif_transpose(source).convert("RGB")
    except Exception:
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

                result = _ensemble(image, extractor, min_face_conf, on_stage)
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

        except NoFaceError:
            status_box.empty()
            st.warning("No matching face found. Try a clearer, front-facing photo.", icon=":material/face_retouching_off:")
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
                    "The first run may take longer as checkpoints load "
                    "sequentially inside the memory-bounded ModelPool."
                )
        return

    _render_result(saved["result"], mode, model_key, crop_padding)


def _render_result(result, mode, model_key, crop_padding):
    sel = result["selected_face"]
    n_faces = result["num_faces_detected"]

    evidence_col, verdict_col = st.columns([1.15, 1.55], gap="medium")

    with evidence_col:
        with st.container(key="evidence"):
            st.markdown("##### :material/center_focus_strong: Visual Evidence")
            st.markdown(
                f":green-badge[:material/face: {n_faces} face{'s' if n_faces != 1 else ''} detected] "
                f":blue-badge[Primary conf {sel['confidence']:.1%}]"
            )
            st.image(result["annotated_image"], caption="Primary analyzed face (bounding box)", width="stretch")

            st.markdown("**Model Input Crops**")
            if mode == ENSEMBLE_MODE:
                with st.container(key="crops"):
                    wide, tight = st.columns(2, gap="small")
                wide.image(result["wide_crop_040"], caption="Wide · 0.40 (Tamarillo)", width="stretch")
                tight.image(result["tight_crop_010"], caption="Tight · 0.10 (SigLIP2 & ViT-v2)", width="stretch")
            else:
                st.image(result["crop"], caption=f"Face crop · padding {crop_padding:.2f}", width=220)

    with verdict_col:
        with st.container(key="assessment"):
            st.markdown("##### :material/analytics: Forensic Assessment")
            if mode == ENSEMBLE_MODE:
                render_ensemble_summary(result)
            else:
                p = float(result["fake_prob"])
                verdict = single_model_verdict(p)
                st.caption(MODEL_REGISTRY[model_key]["name"] + " · Uncalibrated")
                tone = "bad" if p >= .65 else "good" if p <= .35 else "review"
                assessment(verdict, tone, [("Fake Score", f"{p:.1%}"), ("Real Score", f"{1-p:.1%}")], p)
                if model_key == "tamarillo-small":
                    st.caption("Tamarillo has limited sensitivity to traditional face-swaps. "
                               "Use this as an alternative check when compression is suspected.")


def render_week3b_video(extractor) -> None:
    from .video_ui import render_video_tab

    render_video_tab(extractor, load_detector("tamarillo-small"), 0.40)
