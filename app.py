"""Traceframe · Run with streamlit run app.py from the project root."""

import base64
import logging

import streamlit as st

from src.detector_config import ENSEMBLE_WEIGHTS, THRESHOLDS
from src.face_extractor import FaceExtractor
from src.week3b_ui import (
    ENSEMBLE_MODE,
    icon,
    note,
    render_detection_controls,
    render_image_tab,
    render_week3b_video,
)

st.set_page_config(
    page_title="Traceframe · Deepfake detection",
    page_icon=":material/fingerprint:",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(max_entries=1)
def _configure_cpu_threads() -> bool:
    try:
        import cv2
        import torch

        cv2.setNumThreads(1)
        torch.set_num_threads(1)
    except Exception:
        logging.exception("Could not configure CPU thread limits")
    return True


@st.cache_resource(max_entries=1, show_spinner="Loading MediaPipe face detector…")
def load_face_extractor(min_confidence: float) -> FaceExtractor:
    return FaceExtractor(min_confidence=min_confidence)


_configure_cpu_threads()

# Streamlit owns the input controls, focus handling and tab navigation.
# Keep presentation rules scoped to our keys and Streamlit's semantic hooks.
st.html("""
<style>
:root {
  --tf-ink:#eff4fa; --tf-body:#c4cfde; --tf-dim:#9baec3;
  --tf-panel:#111925; --tf-inset:#0c131e; --tf-edge:#283547;
  --tf-teal:#51e1d0; --tf-blue:#80b3ff; --tf-violet:#b39aff;
  --tf-ok:#69e1b2; --tf-mid:#ffc675; --tf-high:#ff879b;
  --tf-mono:ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",monospace;
  --tf-pad:clamp(17px,1.8vw,26px);
}
[data-testid="stMainBlockContainer"] {
  max-width:1350px; padding:3.75rem clamp(20px,3.5vw,60px) 3.25rem;
}
[data-testid="stSidebarUserContent"] {padding:0 0 2rem}
[data-testid="stSidebarContent"] {padding-inline:12px}
[data-testid="stCaptionContainer"] {opacity:1}
[data-testid="stSidebarHeader"] {height:3.75rem;padding-inline:1rem}
[data-testid="stCaptionContainer"] p {color:var(--tf-dim);font-size:.88rem;line-height:1.45}
.tf {color:var(--tf-ink);line-height:1.45;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.tf small,.tf .muted {display:block;font-size:.89rem;color:var(--tf-dim);line-height:1.45}
.tf b,.tf strong {font-weight:600}
.tf .symbol {
  font:400 1.3rem/1 "Material Symbols Rounded";white-space:nowrap;
  display:inline-block;letter-spacing:normal;text-transform:none;color:var(--tf-teal);
  flex:none;user-select:none;font-feature-settings:"liga";
}
.tf .flex,.tf.flex {display:flex;align-items:center;gap:.55rem}
.tf .split,.tf.split {display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.6rem}
.tf .kicker,.tf.kicker {
  font:600 .715rem/1.5 var(--tf-mono);color:var(--tf-dim);
  letter-spacing:.105em;text-transform:uppercase;
}
.tf .title {font-size:clamp(2.05rem,3vw,2.7rem);font-weight:700;line-height:1.12;letter-spacing:-.045em}
.tf .deck {color:var(--tf-dim);font-size:1.02rem;margin-top:.48rem}
.tf.masthead {padding:0 0 .55rem}
.tf .runtime {gap:1rem;font-size:.875rem;color:var(--tf-body)}
.tf .runtime .symbol {font-size:1.18rem;color:var(--tf-dim)}
.tf .runtime>span+span {border-left:1px solid #354258;padding-left:1rem}
.tf .chip {
  display:inline-flex;align-items:center;gap:6px;
  border:1px solid #304057;border-radius:6px;padding:4px 8px;
  font:500 .765rem/1.35 var(--tf-mono);color:#c4d4e8;background:#172335;
}
.tf .chips {display:flex;gap:7px;flex-wrap:wrap}
.tf .section,.tf.section {font-size:1.16rem;line-height:1.3;font-weight:600;letter-spacing:-.02em}
.tf .brand {font-weight:700;font-size:1.56rem;letter-spacing:-.04em;gap:.7rem}
.tf .brand img {width:36px;height:36px}
.tf.brandline {border-bottom:1px solid var(--tf-edge);padding:0 0 1.3rem;margin-bottom:.4rem}

/* Sidebar and controls */
.st-key-week3b_detection_mode [role="radiogroup"] {gap:7px;align-items:stretch}
.st-key-week3b_detection_mode [role="radiogroup"]>div {width:100%}
.st-key-week3b_detection_mode [data-testid="stRadioOption"] {
  display:flex;width:100%;border-radius:10px;border:1px solid var(--tf-edge);
  padding:.68rem .7rem;margin:0;background:#131d2b;transition:background .15s;
}
.st-key-week3b_detection_mode [data-testid="stRadioOption"] p {font-size:.905rem;line-height:1.35;color:var(--tf-body);text-wrap:balance}
.st-key-week3b_detection_mode [data-testid="stRadioOption"]:hover {border-color:#496177}
.st-key-week3b_detection_mode [data-testid="stRadioOption"][data-selected] {
  background:#112e33;border-color:#28776f;
}
.st-key-week3b_detection_mode [data-selected] p {color:#9ff5e8;font-weight:600}
.st-key-week3b_detection_mode [data-testid="stRadioOption"]:focus-within {outline:2px solid var(--tf-teal)}
[data-testid="stSidebar"] [data-testid="stExpander"] summary {min-height:44px}
[data-testid="stSidebar"] [data-testid="stExpanderIcon"] {color:var(--tf-teal)}
.tf.reference {border-top:1px solid var(--tf-edge);margin-top:.3rem;padding-top:1.25rem}
.tf .weights {display:flex;gap:3px;overflow:hidden;border-radius:8px;margin:14px 0;height:7px}
.tf .weight {font-size:.91rem;color:var(--tf-body);margin-top:.45rem}
.tf .dot {height:8px;width:8px;border-radius:50%;display:inline-block;background:var(--dot)}
.tf .bands {margin-top:1.4rem}
.tf .bounds {margin:.6rem 0 .3rem;font-size:.85rem;font-weight:600}
.tf .ok {color:var(--tf-ok)} .tf .high {color:var(--tf-high)}
[role="tablist"] {gap:clamp(.75rem,2.2vw,2.35rem)}
[role="tab"] {padding:0 .1rem .8rem;color:var(--tf-dim)}
[role="tab"] p {font-size:1rem;font-weight:600}
[role="tab"] [role="img"] {font-size:1.27em;margin-right:.25rem}
[role="tab"][aria-selected="true"] {color:var(--tf-teal)}
[role="tabpanel"] {padding-top:1.45rem}

/* Intake and preview panels */
:is(.st-key-intake,.st-key-clip,.st-key-evidence,.st-key-assessment,.st-key-graph,
    .st-key-gallery,.st-key-player,.st-key-summary,.st-key-photo,.st-key-ready,.st-key-video-ready) {
  padding:var(--tf-pad);border-radius:16px;background:var(--tf-panel);
  border:1px solid var(--tf-edge);box-shadow:0 5px 22px #02060b1c;
}
:is(.st-key-intake,.st-key-clip) [data-testid="stFileUploaderDropzone"] {
  background:var(--tf-inset);border:1px dashed #40556e;border-radius:12px;
  transition:border-color .16s,background-color .16s;
}
:is(.st-key-intake,.st-key-clip) [data-testid="stFileUploaderDropzone"]:is(:hover,:focus-within) {
  background-color:#10212b;border-color:var(--tf-teal);
}
[data-testid="stFileUploaderDropzone"] button {
  color:var(--tf-ink);border:1px solid #3a4e66;background:#1c2a3c;
  padding:.5rem 1.35rem;border-radius:8px;
}
[data-testid="stFileUploaderDropzone"] button:hover {border-color:var(--tf-teal);color:var(--tf-teal)}
[data-testid="stFileUploaderDropzoneInstructions"] span {color:var(--tf-dim);font-size:.84rem}
:is(.st-key-image-start,.st-key-video-start) [data-testid="stFileUploaderDropzone"] {
  justify-content:center;align-items:center;flex-direction:column;gap:.7rem;
  text-align:center;padding:1rem;
  background-image:radial-gradient(ellipse at 50% 25%,#19334766,transparent 75%);
}
.st-key-image-start [data-testid="stFileUploaderDropzone"] {min-height:264px}
.st-key-video-start [data-testid="stFileUploaderDropzone"] {min-height:212px}
:is(.st-key-image-start,.st-key-video-start) [data-testid="stFileUploaderDropzone"]::before {
  content:"cloud_upload";font:400 2rem/1 "Material Symbols Rounded";color:var(--tf-teal);
  display:grid;place-items:center;border:1px solid #215254;background:#122e36;
  height:58px;width:58px;border-radius:17px;margin-bottom:4px;
}
:is(.st-key-image-start,.st-key-video-start) [data-testid="stFileUploaderDropzone"]>span {order:2;margin-top:6px}
:is(.st-key-image-start,.st-key-video-start) [data-testid="stFileUploaderDropzoneInstructions"] {
  display:flex;flex:0 1 auto;flex-direction:column;align-items:center;gap:4px;
}
.st-key-image-start [data-testid="stFileUploaderDropzoneInstructions"]::before {content:"Drag and drop an image here"}
.st-key-video-start [data-testid="stFileUploaderDropzoneInstructions"]::before {content:"Drag and drop a video here"}
[data-testid="stFileUploaderDropzoneInstructions"]::before {font-weight:600;font-size:1.12rem;color:var(--tf-ink)}
button[kind="primary"] {min-height:47px;background:var(--tf-teal);border:0;color:#052823;border-radius:10px}
button[kind="primary"] p {font-weight:600;font-size:1rem}
button[kind="primary"]:disabled {background:#1b4148;color:#94c5c7;opacity:1;cursor:not-allowed}
button[kind="primary"]:hover:enabled {background:#86f3e6;color:#062923}
.st-key-image-controls [data-testid="stFileUploaderDropzone"] button,
.st-key-video-controls [data-testid="stFileUploaderDropzone"] button {padding:.25rem .45rem}
@media(min-width:1001px) {
  :is(.st-key-image-start,.st-key-video-start) :is([data-testid="stElementContainer"],[data-testid="stHtml"]):has(.tf.guide),
  :is(.st-key-image-start,.st-key-video-start) [data-testid="stLayoutWrapper"]:has(> :is(.st-key-intake,.st-key-clip)),
  :is(.st-key-image-start,.st-key-video-start) .tf.guide {height:100%}
  .st-key-image-start .st-key-intake,.st-key-video-start .st-key-clip {justify-content:space-between}
}
.tf.guide {display:flex;flex-direction:column;overflow:hidden;border:1px solid var(--tf-edge);border-radius:16px;background:var(--tf-panel)}
.tf .art {
  flex:1 0 auto;display:grid;place-items:center;border-bottom:1px solid var(--tf-edge);
  background:radial-gradient(ellipse,#10515455,transparent 70%),
    linear-gradient(#29475740 1px,transparent 1px),linear-gradient(90deg,#29475740 1px,transparent 1px),#0b1722;
  background-size:auto,24px 24px,24px 24px,auto;background-position:center;
}
.tf .art img {display:block;width:100%;height:194px;object-fit:contain}
.tf .steps {padding:1.25rem var(--tf-pad) 1.4rem}
.tf .step {display:grid;grid-template-columns:1.85rem 1fr;gap:.7rem;margin-top:1.05rem;align-items:start}
.tf .index {
  font:500 .78rem/1 var(--tf-mono);color:var(--tf-teal);display:grid;place-items:center;
  background:#132f36;border:1px solid #1d454b;width:1.8rem;height:1.8rem;border-radius:8px;
}
.tf .step b {display:block;line-height:1.3;margin-bottom:2px;font-size:.97rem}
.tf.note {align-items:flex-start;gap:.75rem;padding:.45rem .1rem 0;color:var(--tf-body);font-size:.94rem}
.tf.note .symbol {color:var(--tf-blue);margin-top:1px}
.tf.note small {margin-top:.15rem}
.tf .filename {margin-top:.4rem}
.tf .hint {margin:.8rem 0 0;color:var(--tf-body)}
:is(.st-key-evidence,.st-key-gallery,.st-key-photo) [data-testid="stImage"] img,.st-key-player video {
  object-fit:contain;border-radius:10px;background:#070c13;max-height:320px;
}
.st-key-evidence .st-key-crops [data-testid="stImage"] img {max-height:172px}
.st-key-gallery [data-testid="stImage"] img {height:190px}
.st-key-player video {max-height:258px;width:100%}

/* Results: every color cue has a label or a numeric boundary. */
.tf .good {--tone:var(--tf-ok)} .tf .review {--tone:var(--tf-mid)} .tf .bad {--tone:var(--tf-high)}
.tf .verdict {color:var(--tone);font-size:clamp(1.12rem,1.6vw,1.45rem);font-weight:600;letter-spacing:-.02em;line-height:1.27}
.tf .verdict .symbol {color:inherit;font-size:1.1em}
.tf .metrics {display:grid;grid-template-columns:repeat(auto-fit,minmax(min(126px,100%),1fr));gap:9px;margin-top:1rem}
.tf .metrics.video {grid-template-columns:repeat(2,minmax(0,1fr))}
.tf .metrics>div {border:1px solid #233044;background:var(--tf-inset);border-radius:11px;padding:12px}
.tf .metrics small {font-size:.85rem}
.tf .metrics b {font-size:clamp(1.4rem,2.2vw,1.85rem);line-height:1.3;letter-spacing:-.03em}
.tf .meter {display:flex;position:relative;height:8px;margin:1.6rem 0 .7rem}
.tf .meter span:first-child {background:var(--tf-ok);border-radius:6px 0 0 6px}
.tf .meter span:nth-child(2) {background:var(--tf-mid);border-inline:3px solid var(--tf-panel)}
.tf .meter span:nth-child(3) {background:var(--tf-high);border-radius:0 6px 6px 0}
.tf .meter i {
  position:absolute;top:-6px;width:5px;height:20px;background:white;
  box-shadow:0 0 0 2px #0a0e15;border-radius:4px;transform:translateX(-50%);
}
.tf .models {border-top:1px solid var(--tf-edge);padding-top:1.2rem;margin-top:.25rem}
.tf .special {margin-top:1rem;font-size:.95rem}
.tf .track {height:6px;background:#253246;margin-top:.5rem;border-radius:5px;overflow:hidden}
.tf .track div {height:100%;background:var(--tone);border-radius:inherit}
.tf .score {color:var(--tone);font-weight:600}
.tf .alert {border-radius:11px;background:#2b241d;border:1px solid #604628;color:var(--tf-mid);padding:1rem}
.tf .alert .symbol {color:inherit}
.tf .alert small {margin-top:.45rem;color:#e5d2b8}
.tf .alert .guard {margin-top:.65rem;border-top:1px solid #584430;padding-top:.6rem}
.tf .alert .guard b {font-size:1.15rem}
.tf .rank {margin-bottom:.1rem}
.tf .legend {display:flex;gap:.5rem 1.2rem;flex-wrap:wrap;color:var(--tf-body);font-size:.875rem}
.tf .legend i {width:18px;border-top:2px dashed var(--line)}
@media(max-width:1150px) {
  .tf .runtime {display:none}
  .tf .metrics:not(.video) {grid-template-columns:repeat(2,minmax(0,1fr))}
  .tf .metrics>div:nth-child(3):last-child {grid-column:1/-1}
}
@media(max-width:1000px) {
  [data-testid="stMainBlockContainer"] {padding-inline:1.1rem}
  :is(.st-key-image-start,.st-key-video-start,.st-key-image-results,.st-key-video-results,
      .st-key-image-controls,.st-key-video-controls) > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] {
    flex-direction:column;
  }
  :is(.st-key-image-start,.st-key-video-start,.st-key-image-results,.st-key-video-results,
      .st-key-image-controls,.st-key-video-controls) > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    width:100%;flex:1 1 auto;
  }
  .st-key-image-start [data-testid="stFileUploaderDropzone"] {min-height:220px}
}
@media(max-width:600px) {
  [data-testid="stMainBlockContainer"] {padding:3.5rem .9rem 2rem}
  .tf .deck {font-size:.94rem}
  [role="tablist"] {gap:.85rem}
  [role="tab"] p {font-size:.87rem}
  [role="tab"] [role="img"] {display:none!important}
  [role="tabpanel"] {padding-top:1rem}
  .tf .art img {height:162px}
  .tf .section {font-size:1.08rem}
  .tf .metrics>div {padding:10px}
  .tf .meter+.split small {font-size:.8rem}
  .tf .chip {font-size:.72rem}
}
</style>
""")


def _sidebar_reference(ensemble: bool) -> None:
    """Use the detector's configured weights and decision bands."""
    if ensemble:
        models = (
            ("tamarillo-small", "Tamarillo", "teal"),
            ("siglip2", "SigLIP2", "blue"),
            ("vit-v2", "ViT-v2", "violet"),
        )
        segments, rows = [], []
        for key, name, tint in models:
            weight = ENSEMBLE_WEIGHTS[key]
            color = f"var(--tf-{tint})"
            segments.append(f'<span style="flex:{weight};background:{color}"></span>')
            rows.append(f"""
              <div class="weight split"><span class="flex">
                <i class="dot" style="--dot:{color}"></i>{name}</span><b>{weight:.0%}</b></div>""")
        low, high = THRESHOLDS["low_thresh"], THRESHOLDS["high_thresh"]
        reference = f"""
          <div class="kicker">Ensemble weights</div>
          <div class="weights" aria-hidden="true">{"".join(segments)}</div>{"".join(rows)}
          <div class="kicker bands">Calibrated bands</div>"""
    else:
        low, high = 0.35, 0.65
        reference = '<div class="kicker">Single model · Uncalibrated</div>'
    st.html(f"""
      <div class="tf reference">{reference}
        <div class="split bounds"><span class="ok">Real ≤ {low:.2%}</span>
        <span class="high">Fake ≥ {high:.2%}</span></div>
        <small>Scores in between are uncertain.</small>
      </div>""")


with st.sidebar:
    logo = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none" stroke="#51e1d0" stroke-width="2.3"
             stroke-linecap="round" aria-hidden="true">
          <path d="M3 12V7Q3 3 7 3H12M24 3H29Q33 3 33 7V12M3 24V29Q3 33 7 33H12M24 33H29Q33 33 33 29V24"/>
          <path stroke-width="1.8" d="M9 18a9 9 0 0 1 18 0v3M11 24c2-2 1-5 2-8a5.5 5.5 0 0 1 10.5 2c0 4 1 6 1.5 7M14 27c3-4 2-7 3-9a1.3 1.3 0 0 1 2.6.3c0 3 0 6 2 9M17.8 26l.6-2"/>
        </svg>"""
    logo_src = base64.b64encode(logo.encode()).decode("ascii")
    st.html(f"""
      <div class="tf brandline"><div class="brand flex">
        <img alt="" src="data:image/svg+xml;base64,{logo_src}">Traceframe
      </div></div>""")
    st.html('<div class="tf kicker">Image detection mode</div>')
    mode, primary_model_key, crop_padding = render_detection_controls()

    with st.expander("Advanced face detection", icon=":material/tune:", expanded=False):
        min_face_conf = st.slider(
            "Min Face Detection Confidence",
            min_value=0.20,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        st.caption("This confidence threshold applies to both photos and video frames.")

    _sidebar_reference(mode == ENSEMBLE_MODE)
    st.caption(
        "Video always uses Tamarillo with 0.40 padding. Only the face detection setting is shared."
    )

st.html(f"""
  <div class="tf masthead split">
    <div>
      <div class="title" role="heading" aria-level="1">Deepfake detection</div>
      <div class="deck">Screen photos and video frames for signs of facial manipulation.</div>
    </div>
    <div class="runtime flex">
      <span class="flex">{icon("face")}BlazeFace</span>
      <span class="flex">{icon("memory")}CPU · Sequential</span>
    </div>
  </div>""")

try:
    extractor = load_face_extractor(min_face_conf)
except Exception:
    logging.exception("Face detector initialization failed")
    st.error("Face detection could not start. Please refresh and try again.")
    st.stop()

tab_image, tab_video = st.tabs(
    [
        ":material/image_search: Image analysis",
        ":material/movie: Video · Frame-level screening",
    ]
)

with tab_image:
    render_image_tab(extractor, min_face_conf, mode, primary_model_key, crop_padding)
    limitation = "Phone HDR, denoising and social-media compression can cause false positives."
    if mode == ENSEMBLE_MODE:
        limitation += (
            " Platt calibration was fitted on benchmark preprocessing. "
            "Calibration under dual-scale crops needs independent validation. "
            "Tamarillo has limited sensitivity to traditional face-swaps."
        )
    note("Scores are screening signals, not proof.", limitation)

with tab_video:
    render_week3b_video(extractor)
