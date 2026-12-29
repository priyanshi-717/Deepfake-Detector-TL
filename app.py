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
    initial_sidebar_state="auto",
)

st.html("""
<style>
:root{--ink:#eef5fa;--dim:#a1b3c3;--edge:#273540;--mint:#56e3cf;--gold:#ffca75;--pink:#ff8594;--panel:#101923}
.block-container{max-width:1320px;padding:4.5rem clamp(1rem,3vw,3.2rem) 3rem}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"]{padding-top:1rem}
[data-testid="stCaptionContainer"] p, [data-testid="stCaptionContainer"] p span{color:var(--dim)!important;line-height:1.55}
[data-testid="stVerticalBlockBorderWrapper"]:has(>div>[data-testid="stVerticalBlock"]){border-radius:16px}
:is(.st-key-intake,.st-key-clip,.st-key-evidence,.st-key-assessment,.st-key-graph,.st-key-gallery,.st-key-player,.st-key-summary){
 background:var(--panel);border:1px solid var(--edge);border-radius:16px;padding:clamp(14px,1.6vw,24px)}
[data-testid="stFileUploaderDropzone"]{background:#0a131c;border:1px dashed #3d6170;border-radius:11px;min-height:78px}
[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--mint)}
button[kind="primary"]{min-height:46px;font-weight:700;background:var(--mint);border:none;color:#052620}
button[kind="primary"]:disabled{background:#223640;color:#a8bdc6;opacity:1}
button[kind="primary"]:hover:enabled{background:#8df6e6;color:#052620}
[role="tablist"]{gap:1.6rem}
button[role="tab"]{padding:0 0 10px;height:auto;min-height:44px}
button[role="tab"] p{font-size:.95rem;font-weight:600}
[role="radiogroup"] label{padding:.65rem .5rem;border:1px solid transparent;border-radius:10px;margin:0;width:100%}
[role="radiogroup"] label:has(input:checked){background:#12302f;border-color:#295954}
[role="radiogroup"] label p{line-height:1.4;font-size:.9rem}
.fx{color:var(--ink);line-height:1.5;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.fx small,.fx .sub{display:block;color:var(--dim);font-size:.84rem;line-height:1.55}
.fx .k,.fx.k{font:600 .7rem/1.5 ui-monospace,monospace;letter-spacing:.13em;text-transform:uppercase;color:var(--mint)}
.fx .title{font-size:clamp(1.75rem,3.2vw,2.65rem);font-weight:680;line-height:1.15;letter-spacing:-.045em;margin:5px 0 8px}
.fx .row,.fx.row{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
.fx .chip{display:inline-block;border-radius:7px;border:1px solid #30434f;background:#172530;color:#c2d7e4;padding:4px 9px;font:500 .76rem/1.5 monospace}
.fx .brand{font-size:1.35rem;letter-spacing:-.04em;font-weight:700;display:flex;align-items:center;gap:12px}
.fx .logo{width:36px;height:36px;border:2px dashed var(--mint);border-radius:11px;display:grid;place-items:center}
.fx .logo:after{content:"";width:17px;height:17px;border:3px double var(--mint);border-radius:100%}
.fx .strip{display:flex;border-radius:6px;overflow:hidden;height:6px;gap:2px;margin:12px 0}
.fx.block{padding:16px;border:1px solid var(--edge);border-radius:12px;background:#0b131c}
.fx .guide{display:grid;grid-template-columns: .95fr 1.2fr;align-items:center;overflow:hidden;border-radius:16px;border:1px solid var(--edge);background:var(--panel)}
.fx .art{height:100%;min-height:245px;display:grid;place-items:center;position:relative;background:radial-gradient(ellipse,#15404477,transparent 72%),linear-gradient(#1c344444 1px,transparent 1px),linear-gradient(90deg,#1c344444 1px,transparent 1px),#0b141d;background-size:auto,24px 24px,24px 24px,auto}
.fx .art img{width:100%;height:244px;object-fit:contain}
.fx .steps{padding:clamp(18px,2.2vw,32px)}
.fx .step{display:grid;grid-template-columns:32px 1fr;gap:10px;margin-top:17px;font-size:.96rem}
.fx .step em{font:500 .8rem monospace;color:var(--mint);padding-top:4px}
.fx .good{--tone:var(--mint)}.fx .bad{--tone:var(--pink)}.fx .review{--tone:var(--gold)}
.fx .decision{color:var(--tone);font-size:1.21rem;font-weight:650;letter-spacing:-.02em}
.fx .numbers{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(118px,100%),1fr));gap:9px;margin:14px 0}
.fx .numbers>div{background:#0b131c;border-radius:10px;padding:12px}
.fx .numbers b{font-size:clamp(1.3rem,2vw,1.75rem);font-weight:600;letter-spacing:-.04em}
.fx .scale{height:8px;position:relative;border-radius:8px;margin:20px 0 9px}
.fx .scale i{position:absolute;background:white;box-shadow:0 0 0 2px #101923;width:4px;height:18px;top:-5px;border-radius:3px;transform:translateX(-50%)}
.fx .special{margin-top:16px}
.fx .track{background:#243340;height:6px;margin-top:7px;border-radius:8px;overflow:hidden}
.fx .track div{background:var(--tone);height:100%;border-radius:8px}
.fx .alert{background:#282318;border:1px solid #59472b;border-radius:12px;padding:15px;color:var(--gold)}
.fx .alert small{color:#e7d5b6;margin-top:6px}
.st-key-evidence img,.st-key-gallery img,.st-key-player video{object-fit:contain;border-radius:10px;background:#080e15;max-height:302px}
.st-key-crops img{max-height:154px}
.st-key-gallery img{height:184px}
@media(max-width:760px){.fx .guide{grid-template-columns:1fr}.fx .art{min-height:155px}.fx .art img{height:155px}
[role="tablist"]{gap:12px}button[role="tab"] p{font-size:.82rem}.fx .runtime{display:none}}
</style>
""")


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
    st.html('<div class="fx"><div class="brand"><span class="logo"></span>Traceframe</div></div>')
    st.divider()
    st.html('<div class="fx k">Image settings</div>')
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

    weights = [ENSEMBLE_WEIGHTS[k] for k in ("tamarillo-small", "siglip2", "vit-v2")]
    segments = "".join(
        f'<div style="width:{w:.0%};background:{color}"></div>'
        for w, color in zip(weights, ["#56e3cf", "#ffca75", "#879ffa"])
    )
    st.html(f"""
    <div class="fx block"><div class="k">Ensemble weights</div>
    <div class="strip">{segments}</div>
    <small>Tamarillo {weights[0]:.0%} · SigLIP2 {weights[1]:.0%} · ViT-v2 {weights[2]:.0%}</small>
    <br><div class="k">Calibrated bands</div>
    <small>Real ≤ {THRESHOLDS['low_thresh']:.2%} · Fake ≥ {THRESHOLDS['high_thresh']:.2%}<br>
    Scores in between are uncertain.</small></div>""")
    st.caption("Video always uses Tamarillo at 0.40 padding. Face detection settings apply to both tabs.")
    st.caption("Phone HDR, denoising and social-media compression can trigger false positives.")

st.html("""
<div class="fx row"><div><div class="k">Media forensics</div>
<div class="title" role="heading" aria-level="1">Deepfake detection</div>
<div class="sub">Inspect a face or review sampled video frames. Scores are screening signals, not proof.</div></div>
<div class="runtime"><span class="chip">BlazeFace</span> <span class="chip">CPU · Sequential</span></div></div>
""")

try:
    extractor = load_face_extractor(min_face_conf)
except Exception:
    logging.exception("Face detector initialization failed")
    st.error("Face detector could not initialize. Please refresh and retry shortly.")
    st.stop()

tab_image, tab_video = st.tabs(
    [
        ":material/image_search: Image Analyzer",
        ":material/videocam: Video · Frame-Level Screening",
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

    if mode.startswith("Calibrated"):
        st.caption("Platt calibration was fitted on benchmark preprocessing. Calibration under dual-scale crops needs independent validation.")

with tab_video:
    render_week3b_video(extractor)
