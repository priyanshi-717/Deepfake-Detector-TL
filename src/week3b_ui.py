"""Traceframe image screening and shared presentation helpers."""

from __future__ import annotations

import base64
import hashlib
import inspect
import io
import logging
from html import escape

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
_MAX_IMAGE_PIXELS = 12_000_000  # 12 MP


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
        label_visibility="collapsed",
        width="stretch",
    )
    if mode == ENSEMBLE_MODE:
        st.sidebar.caption(
            "Tamarillo (0.40) targets modern AI imagery and accounts for compression. "
            "SigLIP2 and corrected ViT-v2 (0.10) inspect fine facial artifacts."
        )
        return mode, "tamarillo-small", 0.40

    if mode == GUARD_MODE:
        st.sidebar.caption(
            "Tamarillo uses 0.40 padding. Use this second opinion when you suspect "
            "compression. It has limited sensitivity to traditional face-swaps."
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


def icon(name: str) -> str:
    """Use the same bundled Material Symbols as the native tabs and buttons."""
    return f'<span class="symbol" aria-hidden="true">{escape(name)}</span>'


def heading(symbol: str, title: str, badge: str = "") -> None:
    tag = f'<span class="chip">{escape(badge)}</span>' if badge else ""
    st.html(f"""
      <div class="tf split">
        <div class="section flex" role="heading" aria-level="2">
          {icon(symbol)}{escape(title)}
        </div>{tag}
      </div>""")


def note(title: str, detail: str) -> None:
    st.html(f"""
      <div class="tf note flex">{icon("info")}
        <div><b>{escape(title)}</b><small>{escape(detail)}</small></div>
      </div>""")


def _scan_art(video: bool) -> str:
    """Self-contained decorative vector. It never depicts an uploaded face."""
    half = """
      <path fill="#112f3c" stroke="#4ab2ba" d="M0-78L-26-74-44-63-56-43-59-18
        -56 2-53 24-43 50-21 72-10 78 0 79Z"/>
      <path fill="#1a4854" d="M0-78L-26-74-18-50 0-39ZM-59-18L-45-11-56 2Z
        M-53 24L-29 14-43 50ZM-12-3L0-16 0 22-9 30ZM-23 45L-8 49 0 62Z"/>
      <path stroke="#4da7b4" opacity=".8" d="M0-78L-18-50-44-63-39-39-56-43-45-23-59-18
        M-26-74L-18-50-39-39-45-23-29-28-18-50 0-39-29-28-10-22 0-39
        M-59-18L-45-11-45-23-56 2-45-11-29-18-29-28
        M0-16L-10-22-12-3-29-18-10-22M0-16L-12-3-28 3-45-11
        M-56 2L-42 10-45-11M-42 10L-28 3-29 14-12-3-9 17-29 14-16 27-9 17 0 22
        M-53 24L-42 10-29 14-53 24-36 31-29 14-23 45-36 31-43 50-23 45
        M-43 50L-24 61-23 45-21 72M-36 31L-16 27-23 45-7 39-9 30-16 27-12-3
        M-16 27L-7 39 0 34-9 30 0 22M-23 45L-10 50 0 52-11 58-23 45
        M-21 72L-11 58-24 61M0 79L-11 58 0 62M-11 58L-10 78"/>
      <path stroke="#8af5e3" fill="#0c2430" d="M-43-9L-34-14-24-13-14-5-27-3-36-5Z"/>
      <path stroke="#74dece" d="M-48-17L-35-23-16-18-9-12M0 22L-9 17-16 27-9 30 0 28
        M-23 45L-6 40 0 41M-23 45L-7 44 0 45M-23 45L-9 50 0 50"/>
      <g fill="#aaffef" stroke="none">
        <circle cx="-28" cy="-9" r="2.1"/><circle cx="-45" cy="-11" r="1.65"/>
        <circle cx="-29" cy="-28" r="1.35"/><circle cx="-16" cy="27" r="1.5"/>
        <circle cx="-23" cy="45" r="1.6"/><circle cx="-42" cy="10" r="1.35"/>
        <circle cx="-18" cy="-50" r="1.35"/><circle cx="-43" cy="50" r="1.2"/>
      </g>"""
    face = f'<g id="face">{half}<g transform="scale(-1 1)">{half}</g></g>'
    if video:
        backdrop = """
          <g stroke="#447283" opacity=".8">
            <path d="M-231-76H231M-231 76H231M-93-64V64M93-64V64"/>
            <path d="M-230-66H230M-230 66H230" stroke-width="6" stroke-dasharray="8 10"/>
          </g>
          <g opacity=".36">
            <use href="#face" transform="translate(-169 0) scale(.65)"/>
            <use href="#face" transform="translate(169 0) scale(.65)"/>
          </g>"""
        transform = "scale(.69)"
        box = "M-81-34V-55H-60M60-55H81V-34M-81 34V55H-60M60 55H81V34"
    else:
        backdrop = """
          <g stroke="#509ca7" opacity=".48">
            <path stroke-dasharray="2 6" d="M-204-40H204M-204 40H204M-120-95V95M120-95V95"/>
            <path d="M-125-40H-115M-120-45V-35M115 40H125M120 35V45
              M-165 40H-155M-160 35V45M155-40H165M160-45V-35"/>
            <path stroke-width="6" stroke-dasharray="1 7" d="M-98-68V68M98-68V68"/>
          </g>"""
        transform = "scale(1)"
        box = "M-79-60V-81H-58M58-81H79V-60M-79 60V81H-58M58 81H79V60"
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="-225 -97 450 194"
        fill="none" stroke-width=".85" stroke-linejoin="round">
      <defs>{face}
        <linearGradient id="beam">
          <stop stop-color="#55f4df" stop-opacity="0"/><stop offset=".5" stop-color="#92fff4"/>
          <stop offset="1" stop-color="#55f4df" stop-opacity="0"/>
        </linearGradient>
      </defs>
      {backdrop}<use href="#face" transform="{transform}"/>
      <path stroke="#68efdc" stroke-width="2" d="{box}"/>
      <path stroke="url(#beam)" stroke-width="9" opacity=".1" d="M-168 8H168"/>
      <path stroke="url(#beam)" stroke-width="1.4" d="M-182 8H182"/>
    </svg>"""
    return base64.b64encode(svg.encode()).decode("ascii")


def guide(video=False, ensemble=True):
    if video:
        steps = [
            (
                "Sample the clip",
                "Use 4–12 evenly spaced frames. Only the highest-confidence face in each frame is scored.",
            ),
            ("Check for peaks", "A Fake Score of 75% or more triggers a peak alert."),
            ("Review the timeline", "Inspect the top three crops and export all samples as CSV."),
        ]
    else:
        steps = [
            ("Locate the face", "BlazeFace marks the highest-confidence face."),
            ("Compare two crops", "Padding is 0.40 for Tamarillo and 0.10 for SigLIP2 and ViT-v2.")
            if ensemble
            else ("Inspect the crop", "See exactly which region the selected model receives."),
            ("Review the scores", "Check where the three specialists disagree.")
            if ensemble
            else (
                "Read the Fake Score",
                "This score is uncalibrated. Scores between 35% and 65% are uncertain.",
            ),
        ]
    rows = "".join(
        f'<div class="step"><span class="index">{i:02}</span>'
        f"<div><b>{title}</b><small>{detail}</small></div></div>"
        for i, (title, detail) in enumerate(steps, 1)
    )
    st.html(f"""
      <div class="tf guide">
        <div class="art"><img alt="" src="data:image/svg+xml;base64,{_scan_art(video)}"></div>
        <div class="steps">
          <div class="kicker" role="heading" aria-level="2">How screening works</div>
          {rows}
        </div>
      </div>""")


def assessment(verdict, tone, metrics, score=None, low=0.35, high=0.65):
    """The meter is only used for images. Video has separate mean and peak scores."""
    symbol = {"good": "check_circle", "review": "policy", "bad": "warning"}[tone]
    cells = "".join(
        f"<div><small>{escape(label)}</small><b>{escape(value)}</b></div>" for label, value in metrics
    )
    meter = ""
    if score is not None:
        meter = f"""
          <div class="meter" aria-hidden="true">
            <span style="width:{low:.4%}"></span>
            <span style="width:{high - low:.4%}"></span>
            <span style="width:{1 - high:.4%}"></span><i style="left:{score:.4%}"></i>
          </div>
          <div class="split"><small>Real ≤ {low:.2%}</small><small>Uncertain</small>
            <small>Fake ≥ {high:.2%}</small></div>"""
    layout = "video" if score is None else ""
    st.html(f"""
      <div class="tf">
        <div class="verdict flex {tone}">{icon(symbol)}<span>{escape(verdict)}</span></div>
        <div class="metrics {layout}">{cells}</div>{meter}
      </div>""")


def _render_specialist_bars(per_model):
    rows = []
    for key in PRODUCTION_MODELS:
        score = float(per_model[key]["fake_prob"])
        if score >= 0.65:
            tone, tag = "bad", "Fake"
        elif score <= 0.35:
            tone, tag = "good", "Real"
        else:
            tone, tag = "review", "Uncertain"
        rows.append(f"""
          <div class="special {tone}">
            <div class="split"><b>{escape(MODEL_REGISTRY[key]["name"])}</b>
              <span class="score">{score:.1%} · {tag}</span></div>
            <small>{RECOMMENDED_PADDING[key]:.2f} padding · {ENSEMBLE_WEIGHTS[key]:.0%} weight</small>
            <div class="track" aria-hidden="true"><div style="width:{score:.3%}"></div></div>
          </div>""")
    st.html(f"""
      <div class="tf"><div class="models">
        <div class="kicker">Specialist breakdown · Fake Score</div>{"".join(rows)}
      </div></div>""")


def render_ensemble_summary(result):
    p = result["calibrated_fake_prob"]
    low, high = THRESHOLDS["low_thresh"], THRESHOLDS["high_thresh"]
    scores = [row["fake_prob"] for row in result["per_model"].values()]
    tone = "bad" if p >= high else "good" if p <= low else "review"
    assessment(
        result["verdict"],
        tone,
        [
            ("Calibrated Fake", f"{p:.1%}"),
            ("Calibrated Real", f"{1 - p:.1%}"),
            ("Specialist spread", f"{100 * (max(scores) - min(scores)):.1f} pp"),
        ],
        p,
        low,
        high,
    )
    if result["disagreement_warning"]:
        # Read the existing specialist output. No second prediction or widget rerun.
        guard = result["per_model"]["tamarillo-small"]["fake_prob"]
        st.html(f"""
          <div class="tf"><div class="alert" role="status">
            <div class="flex">{icon("warning")}<b>Strong disagreement</b></div>
            <small>Tamarillo favors Real while SigLIP2 favors Fake. Compression or a change
              in image source may contribute. Review the image manually.</small>
            <div class="guard split">Tamarillo-only Fake Score <b>{guard:.1%}</b></div>
            <small>Uncalibrated score from this run. No extra inference.
              Tamarillo has limited sensitivity to traditional face-swaps.</small>
          </div></div>""")
    _render_specialist_bars(result["per_model"])
    st.caption(
        "Spread is the highest minus the lowest Fake Score, in percentage points (pp). "
        "Specialist labels use 35% and 65%. The ensemble combines weighted logits."
    )


def source_panels(upload_key, *, video=False, ensemble=True):
    """Keep the same widget keys as the intake shrinks after file selection."""
    key = "clip" if video else "intake"
    kind = "video" if video else "image"
    if st.session_state.get(upload_key) is None:
        with st.container(key=f"{kind}-start"):
            left, right = st.columns([1.03, 1], gap="small")
            with right:
                guide(video=video, ensemble=ensemble)
            panel = left.container(key=key)
            return panel, panel

    panel = st.container(key=key)
    with panel.container(key=f"{kind}-controls"):
        upload_col, action_col = st.columns([2.3, 1], gap="medium", vertical_alignment="center")
    return upload_col, action_col


def ready_panel(title: str, action: str, detail: str) -> None:
    heading("play_circle", title)
    st.html(f"""
      <div class="tf">
        <div>Select <b>{escape(action)}</b> to {escape(detail)}</div>
        <small class="hint">The first run may take longer while model weights load
          sequentially on the CPU.</small>
      </div>""")


def _ensemble(image, extractor, confidence, on_stage):
    """Support the original detector and the newer progress-enabled interface."""
    kwargs = dict(detector_loader=load_detector, low_ram=True)
    if "progress_callback" in inspect.signature(run_calibrated_ensemble).parameters:
        kwargs["progress_callback"] = on_stage
    on_stage("Checking the primary face and running three specialists…")
    result = run_calibrated_ensemble(image, extractor, confidence, **kwargs)
    if "selected_face" not in result or "num_faces_detected" not in result:
        # Older detectors select the highest-confidence tight crop.
        faces = extract_image_faces(image, extractor, 0.10, confidence)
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
    """Validate bytes and pixel dimensions before decoding, then cache small previews."""
    upload_col, act_col = source_panels(
        "week3b_image_upload",
        ensemble=mode == ENSEMBLE_MODE,
    )
    with upload_col:
        heading("image", "Image source", "≤ 8 MB · ≤ 12 MP")
        upload = st.file_uploader(
            "Upload a portrait or photo for face-level analysis",
            type=["jpg", "jpeg", "png", "webp"],
            key="week3b_image_upload",
            max_upload_size=8,
            label_visibility="collapsed",
        )
    with act_col:
        analyze = st.button(
            "Analyze image",
            type="primary",
            icon=":material/center_focus_strong:",
            width="stretch",
            disabled=upload is None,
            key="week3b_image_analyze",
        )
        if upload is None:
            st.caption("For best results, choose a clear, front-facing photo.")

    if upload is None:
        st.session_state.pop(_STATE, None)
        return

    data = upload.getvalue()
    if len(data) > _MAX_IMAGE_BYTES:
        st.session_state.pop(_STATE, None)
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
            image = ImageOps.exif_transpose(source).convert("RGB")
            img_w, img_h = image.size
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
            st.warning(
                "No matching face found. Try a clearer, front-facing photo.",
                icon=":material/face_retouching_off:",
            )
            return
        except Exception:
            status_box.empty()
            logging.exception("Image analysis failed")
            st.error("Analysis could not be completed. Please retry with a smaller image.")
            return

    if saved is None:
        with st.container(key="image-results"):
            left, right = st.columns([1, 1.23], gap="small")
        with left, st.container(key="photo"):
            heading("image", "Photo preview")
            st.image(_small_crop(image, (480, 480)), width="stretch")
            st.html(f"""<div class="tf"><small class="filename">{escape(upload.name)}
                · {img_w} × {img_h} px · {len(data) / 1024:.0f} KB</small></div>""")
        with right, st.container(key="ready"):
            ready_panel("Ready to screen", "Analyze image", f"run {mode} on this photo.")
        return

    _render_result(saved["result"], mode, model_key, crop_padding)


def _render_result(result, mode, model_key, crop_padding):
    sel = result["selected_face"]
    n_faces = result["num_faces_detected"]
    with st.container(key="image-results"):
        evidence_col, verdict_col = st.columns([1, 1.3], gap="small")

    with evidence_col, st.container(key="evidence"):
        heading("center_focus_strong", "Visual evidence")
        st.html(f"""
          <div class="tf"><div class="chips">
            <span class="chip">{n_faces} face{"s" if n_faces != 1 else ""} detected</span>
            <span class="chip">Face confidence {sel["confidence"]:.1%}</span>
          </div></div>""")
        st.image(
            result["annotated_image"],
            caption="Primary face selected for analysis",
            width="stretch",
        )
        st.html('<div class="tf kicker">Model input crops</div>')
        with st.container(key="crops"):
            if mode == ENSEMBLE_MODE:
                wide, tight = st.columns(2, gap="small", wrap=False)
                wide.image(result["wide_crop_040"], caption="Wide · 0.40 · Tamarillo", width="stretch")
                tight.image(
                    result["tight_crop_010"], caption="Tight · 0.10 · SigLIP2 & ViT-v2", width="stretch"
                )
            else:
                st.image(result["crop"], caption=f"Face crop · {crop_padding:.2f} padding", width=220)

    with verdict_col, st.container(key="assessment"):
        if mode == ENSEMBLE_MODE:
            heading("analytics", "Image assessment", "3-model ensemble")
            render_ensemble_summary(result)
        else:
            heading("analytics", "Image assessment", "Uncalibrated")
            p = float(result["fake_prob"])
            st.caption(MODEL_REGISTRY[model_key]["name"])
            tone = "bad" if p >= 0.65 else "good" if p <= 0.35 else "review"
            assessment(
                single_model_verdict(p),
                tone,
                [
                    ("Fake Score", f"{p:.1%}"),
                    ("Real Score", f"{1 - p:.1%}"),
                ],
                p,
            )
            if model_key == "tamarillo-small":
                st.caption(
                    "Tamarillo has limited sensitivity to traditional face-swaps. "
                    "Use this as an alternative check when compression is suspected."
                )


def render_week3b_video(extractor) -> None:
    from .video_ui import render_video_tab

    try:
        detector = load_detector("tamarillo-small")
    except Exception:
        logging.exception("Video detector initialization failed")
        st.error("Video screening could not start. Please refresh and try again.")
        return
    render_video_tab(extractor, detector, 0.40)
