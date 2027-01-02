"""Shared UI styles, sample discovery, HTML cards, and dark-mode forensic charts.

Provides rendering, asset-card, and Matplotlib helpers for the Streamlit app
(``apps/app.py``).
"""

from __future__ import annotations

import base64
from functools import lru_cache
import io
import os
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src.detector import DetectionResult, classify_score
from src.explainability import FaceExplanation, ZONE_ORDER

DARK_BG = "#0e1117"
DARK_PANEL = "#161b22"
DARK_BORDER = "#30363d"
DARK_TEXT = "#e6edf3"
DARK_MUTED = "#9ba3b0"

WIZARD_STEPS: list[tuple[int, str]] = [
    (1, "Media Type"),
    (2, "Upload Media"),
    (3, "Suspect Type"),
    (4, "Scan"),
    (5, "Verdict"),
]

DEFAULT_CPU_THREADS: int = max(2, min(8, os.cpu_count() or 4))

DEVICE_MODES: dict[str, tuple[str, int]] = {
    "Auto — Use GPU if Available": ("auto", 2),
    "CPU — User Laptop (Full CPU Cores)": ("cpu", DEFAULT_CPU_THREADS),
    "CPU — HF Spaces Simulation (2-vCPU)": ("cpu", 2),
}

VERDICT_STYLES: dict[str, dict[str, str]] = {
    "Real": {
        "bg": "#0f2419",
        "border": "#22c55e",
        "badge": "#16a34a",
        "text": "#dcfce7",
        "meaning": "Safely in the Real range — no strong deepfake or AI-synthesis cues were found.",
    },
    "Likely Real (Inspection Requested)": {
        "bg": "#182412",
        "border": "#84cc16",
        "badge": "#65a30d",
        "text": "#ecfccb",
        "meaning": "Leans Real, but sits close enough to the boundary that a quick visual check is smart.",
    },
    "Likely Fake (Inspection Requested)": {
        "bg": "#2a1d0c",
        "border": "#f59e0b",
        "badge": "#d97706",
        "text": "#fef3c7",
        "meaning": "Borderline suspicious — check the Face Overlay and AI Jury Vote tab before deciding.",
    },
    "Fake": {
        "bg": "#2b1215",
        "border": "#ef4444",
        "badge": "#dc2626",
        "text": "#fee2e2",
        "meaning": "Strong deepfake or AI-generation evidence crossed the high-confidence threshold.",
    },
    "No Face Detected": {
        "bg": "#1b222c",
        "border": "#64748b",
        "badge": "#475569",
        "text": "#e2e8f0",
        "meaning": "No clear human face was detected, so the face detectors could not evaluate it.",
    },
}

ROUTE_SHORT_INFO: dict[tuple[str, str], tuple[str, str, str]] = {
    ("photo", "classic_gan"): ("🎭 Classic AI / GAN", "StyleGAN & classic AI face generators.", "Top-3"),
    ("photo", "modern_genai"): ("✨ Modern Gen-AI", "GPT-4o, FLUX, Midjourney & DALL-E 3.", "Top-3"),
    ("photo", "face_swap"): ("🔄 Face-Swap Still", "Swapped faces (Celeb-DF / FF++ stills).", "Pair"),
    ("photo", "auto"): ("🧭 Auto / Not Sure", "Balanced check across all 4 photo detectors.", "Top-4"),
    ("video", "face_swap"): ("🔄 Face-Swap Video", "Swapped celebrity or identity video clips.", "Pair"),
    ("video", "genai"): ("✨ Full AI-Generated", "Fast check for Sora, Veo3, Wan2.1 & Pika.", "1 Model"),
    ("video", "lip_sync"): ("👄 Lip-Sync / Reenact", "Wav2Lip, Face2Face & NeuralTextures.", "GenD-CLIP"),
    ("video", "auto"): ("🧭 Auto / Not Sure", "Balanced all-track video manipulation check.", "Lean-3"),
}

COLUMN_GUIDES: dict[str, tuple[str, str]] = {
    "annotated": (
        "Colored boxes show every detected face and its `0%–100%` risk score.",
        "**How to read this:** Each box (`F1`, `F2`, ...) shows one detected face. "
        "**Green** = Real, **Orange** = Borderline (inspect closely), **Red** = Fake. "
        "When multiple faces appear, the overall verdict follows the highest-risk face.",
    ),
    "overlay": (
        "Yellow/red spots mark the facial areas that pushed the Fake score higher.",
        "**How to read this:** Glowing spots highlight where the AI focused when raising `P(Fake)`. "
        "Uncolored areas did not drive suspicion. If a **Border Drift** warning appears, focus drifted onto "
        "background edges — inspect the face carefully rather than trusting the heatmap alone.",
    ),
    "residual": (
        "Highlights unnatural smooth AI skin, compression blocks, or mouth/jaw seams.",
        "**How to read this:** Strips away normal colors to expose fine pixel textures. Look for "
        "**very dark smooth skin** (airbrushed AI cheeks), **tiny square grid blocks** (WhatsApp/JPEG compression), "
        "or **bright mouth/jaw outlines** (blending seams; natural eyelashes and teeth also glow).",
    ),
    "jury": (
        "Bars past the orange dashed cutoff line voted **Fake**; bars left of it voted **Real**.",
        "**How to read this:** Each bar is an independent AI model casting its vote. "
        "**Unanimous** agreement gives strong confidence. When one model spikes high while others stay near `0%` "
        "(**Split Jury**), heavy compression or low clarity likely confused that single model.",
    ),
    "zones": (
        "Shows % of AI focus across face zones + whether the crop was sharp or blurry.",
        "**How to read this:** Breaks down how much attention hit **Eyes & Forehead**, **Nose & Cheeks**, "
        "**Mouth & Jawline**, vs. **Outer Edge**. **Face Clarity** tells you if the face was sharp enough — "
        "tiny blurry faces give weaker forensic signals.",
    ),
    "timeline": (
        "Tracks Fake score across 16 evenly spaced frames; red dot = peak frame above.",
        "**How to read this:** We sample **16 evenly spaced frames** from start to end of your `.mp4` video. "
        "Any blue dot above the **orange cutoff line** looks suspicious; the **red dot** marks the worst frame "
        "shown in the Visual Face Inspection tab.",
    ),
}

SHARED_WIZARD_CSS = """
.hero-box {
    background: linear-gradient(135deg, #111827 0%, #161b22 100%);
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 10px;
}
.stepper-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}
.step-pill {
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid #30363d;
    background: #161b22;
    color: #9ba3b0;
}
.step-pill.active {
    border-color: #38bdf8;
    background: #0c273b;
    color: #7dd3fc;
}
.step-pill.done {
    border-color: #22c55e66;
    background: #0f2419;
    color: #86efac;
}
.scan-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin: 12px 0 10px 0;
}
.scan-frame {
    position: relative;
    width: 100%;
    max-width: 270px;
    border-radius: 12px;
    overflow: hidden;
    border: 2px solid #38bdf8;
    box-shadow: 0 0 24px rgba(56, 189, 248, 0.28);
}
.scan-frame img {
    width: 100%;
    display: block;
    filter: brightness(0.84) contrast(1.06);
}
.scan-beam {
    position: absolute;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, transparent, #38bdf8, #67e8f9, #38bdf8, transparent);
    box-shadow: 0 0 18px 4px rgba(56, 189, 248, 0.80);
    animation: scanSweep 1.6s ease-in-out infinite;
}
.scan-tag {
    position: absolute;
    bottom: 10px;
    left: 12px;
    background: rgba(15, 23, 42, 0.88);
    color: #67e8f9;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 0.78rem;
    font-weight: 700;
    border: 1px solid #38bdf866;
}
@keyframes scanSweep {
    0% { top: 2%; }
    50% { top: 94%; }
    100% { top: 2%; }
}
.df-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 14px;
}
"""


@lru_cache(maxsize=8)
def load_asset_b64(path_str: str) -> str:
    """Read and cache a small static UI asset as base64 ASCII."""
    return base64.b64encode(Path(path_str).read_bytes()).decode("ascii")


def render_card_preview_html(asset_path: Path, mime_type: str, alt: str) -> str:
    """Return a non-interactive full-face card preview (no cropping or fullscreen hover)."""
    if not asset_path.is_file():
        return ""
    b64 = load_asset_b64(str(asset_path))
    return (
        '<div style="width:100%; height:255px; background:#000000; border-radius:10px; '
        'overflow:hidden; display:flex; align-items:center; justify-content:center; margin-bottom:8px;">'
        f'<img src="data:{mime_type};base64,{b64}" alt="{alt}" '
        'style="max-width:100%; max-height:100%; width:auto; height:auto; object-fit:contain; '
        'display:block; pointer-events:none; user-select:none;" />'
        "</div>"
    )


def build_sample_catalog(repo_root: Path) -> dict[str, list[tuple[str, Path, str]]]:
    """Discover optional local sample demos for one-click testing when available."""
    photo_candidates = [
        ("Sample: StyleGAN Fake Portrait", repo_root / "data" / "face_photos" / "fake" / "00QKZTHTLF.jpg", "classic_gan"),
        ("Sample: Real Portrait", repo_root / "data" / "face_photos" / "real" / "00113.jpg", "classic_gan"),
        ("Sample: Group Photo (Multi-Face)", repo_root / "samples_week1_chcek" / "IMG-20250106-WA0010.jpg", "auto"),
    ]
    photos = [(lbl, p, rk) for lbl, p, rk in photo_candidates if p.is_file()]

    videos: list[tuple[str, Path, str]] = []
    lip_dir = repo_root / "data" / "videos_track3" / "fake_lipsync"
    if lip_dir.is_dir():
        clips = sorted(lip_dir.glob("fav_wav2lip_*.mp4"))
        if clips:
            videos.append(("Sample: Wav2Lip Lip-Sync Fake (.mp4)", clips[0], "lip_sync"))
    real_vid_dir = repo_root / "data" / "videos" / "celeb_real"
    if real_vid_dir.is_dir():
        real_clips = sorted(real_vid_dir.glob("*.mp4"))
        if real_clips:
            videos.append(("Sample: Real Celebrity Clip (.mp4)", real_clips[0], "auto"))

    return {"photo": photos, "video": videos}


def encode_scan_thumbnail_b64(source: Image.Image | Path) -> str | None:
    """Encode a <= 380px preview thumbnail as JPEG base64 for the animated scan card."""
    try:
        if isinstance(source, Image.Image):
            im = source.copy()
        elif isinstance(source, Path):
            cap = cv2.VideoCapture(str(source))
            ok, bgr = cap.read()
            cap.release()
            if not ok or bgr is None:
                return None
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        else:
            return None

        im.thumbnail((380, 380))
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=84)
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def render_hero_html() -> str:
    """Return the shared top hero header HTML."""
    return """
    <div class="hero-box">
        <h1 style="margin:0; font-size:1.55rem; font-weight:700; color:#e6edf3;">🛡️ AI Deepfake Detector</h1>
        <p style="margin:4px 0 0 0; color:#9ba3b0; font-size:0.9rem;">
            Check photos and short <code>.mp4</code> clips with specialized AI detectors and plain-English visual evidence.
        </p>
    </div>
    """


def render_stepper_html(current_step: int) -> str:
    """Render clean 5-step progress pills at the top of the active screen."""
    pills: list[str] = []
    for num, label in WIZARD_STEPS:
        if num < current_step:
            pills.append(f'<span class="step-pill done">✓ {num}. {label}</span>')
        elif num == current_step:
            pills.append(f'<span class="step-pill active">{num}. {label}</span>')
        else:
            pills.append(f'<span class="step-pill">{num}. {label}</span>')
    return f'<div class="stepper-bar">{"".join(pills)}</div>'


def render_scan_card_html(thumb_b64: str | None) -> str:
    """Return the animated laser-beam scan thumbnail HTML."""
    if not thumb_b64:
        return ""
    return f"""
    <div class="scan-wrap">
        <div class="scan-frame">
            <img src="data:image/jpeg;base64,{thumb_b64}" alt="Scanning media" />
            <div class="scan-beam"></div>
            <div class="scan-tag">SCANNING FOR MANIPULATION</div>
        </div>
    </div>
    """


def render_scan_progress_html(pct_int: int, status_msg: str) -> str:
    """Return a single clean dark-mode scan progress bar for Screen 4."""
    clamped = max(0, min(100, int(pct_int)))
    return f"""
    <div style="max-width:480px; margin:8px auto 4px auto;">
        <div style="display:flex; justify-content:space-between; color:#e6edf3; font-size:0.9rem; font-weight:600; margin-bottom:6px;">
            <span>{status_msg}</span>
            <span style="color:#38bdf8;">{clamped}%</span>
        </div>
        <div style="background:#161b22; border:1px solid #30363d; height:10px; border-radius:999px; overflow:hidden;">
            <div style="width:{clamped}%; height:100%; background:linear-gradient(90deg, #0284c7, #38bdf8); border-radius:999px; transition:width 0.25s ease;"></div>
        </div>
    </div>
    """


def render_verdict_banner_html(
    result: DetectionResult,
    exp: FaceExplanation | None,
    explain_sec: float | None = None,
) -> str:
    """Return HTML for the dark-themed Verdict Hero card and risk bar."""
    del exp  # Kept for signature symmetry; summary bullets are rendered separately
    style = VERDICT_STYLES.get(result.verdict, VERDICT_STYLES["No Face Detected"])
    score_pct = (result.p_fake or 0.0) * 100.0
    score_str = f"{result.p_fake:.1%}" if result.p_fake is not None else "N/A"
    exp_part = f" + Visuals: <b>{explain_sec:.2f}s</b>" if explain_sec is not None else ""
    return f"""
    <div style="background:{style['bg']}; border:1px solid {style['border']}55;
                border-left:6px solid {style['border']}; padding:16px 20px;
                border-radius:12px; margin-bottom:12px;">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
            <span style="font-size:1.35rem; font-weight:700; color:{style['text']};">
                Verdict: {result.verdict}
            </span>
            <span style="background:{style['badge']}; color:#ffffff; padding:4px 12px;
                         border-radius:999px; font-weight:700; font-size:0.95rem;">
                Fake Score: {score_str}
            </span>
        </div>
        <div style="background:#0b1220; height:8px; border-radius:999px; margin:10px 0 8px 0; overflow:hidden;">
            <div style="width:{min(max(score_pct, 2.0), 100.0):.1f}%; height:100%; background:{style['border']}; border-radius:999px;"></div>
        </div>
        <div style="color:{style['text']}; opacity:0.92; font-size:0.94rem;">
            {style['meaning']}
        </div>
        <div style="color:#9ba3b0; margin-top:6px; font-size:0.83rem;">
            Route: <b>{result.route.display_name}</b> ({result.route.ensemble_name}) &bull;
            Cutoff T = <b>{result.threshold:.1%}</b> &bull;
            Faces: <b>{result.num_faces_analyzed}</b> &bull;
            Detection: <b>{result.elapsed_sec:.2f}s</b>{exp_part} ({result.device.upper()})
        </div>
    </div>
    """


def render_verdict_summary_md(exp: FaceExplanation | None) -> str:
    """Format Quick Summary bullets as markdown."""
    if exp is None:
        return "No human face was detected in this file, so facial heatmaps and Jury Vote charts could not run."
    bullets = "\n".join(f"- {line}" for line in exp.summary.splitlines())
    return f"#### Quick Summary: Why Did It Decide This?\n{bullets}"


def build_multiface_rows(result: DetectionResult) -> list[dict[str, Any]]:
    """Build per-face tabular rows for multi-face photo results."""
    rows: list[dict[str, Any]] = []
    for rank, fp in enumerate(result.face_predictions, start=1):
        row: dict[str, Any] = {
            "Face": f"F{rank}",
            "Verdict": fp.verdict,
            "Fake Score": f"{fp.p_fake:.1%}",
            "Sharpness": round(fp.sharpness, 1),
        }
        for mk, mv in fp.model_scores.items():
            row[mk] = f"{mv:.1%}"
        rows.append(row)
    return rows


def build_video_timeline_rows(result: DetectionResult) -> list[dict[str, Any]]:
    """Build per-frame prediction rows for video inspection tables."""
    rows: list[dict[str, Any]] = []
    for item in result.frame_timeline:
        t_sec = item.get("timestamp_sec")
        p_fake_val = float(item["p_fake"])
        verdict_val = str(item.get("verdict") or classify_score(p_fake_val, result.route)[0])
        row: dict[str, Any] = {
            "Frame": f"#{int(item['frame_index'])}",
            "Time (s)": round(float(t_sec), 2) if t_sec is not None else "-",
            "Faces": int(item.get("num_faces", 1)),
            "Verdict": verdict_val,
            "Fake Score": f"{p_fake_val:.1%}",
        }
        for mk, mv in item.get("model_scores", {}).items():
            row[mk] = f"{float(mv):.1%}"
        rows.append(row)
    return rows


def _style_dark_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(DARK_PANEL)
    ax.tick_params(colors=DARK_TEXT, labelsize=8.5)
    ax.xaxis.label.set_color(DARK_MUTED)
    ax.yaxis.label.set_color(DARK_TEXT)
    ax.title.set_color(DARK_TEXT)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color(DARK_BORDER)
    ax.grid(axis="x", color=DARK_BORDER, alpha=0.55, linestyle=":")


def create_jury_figure(exp: FaceExplanation, threshold: float) -> plt.Figure:
    """Create dark-themed horizontal AI Jury Vote chart vs. calibrated cutoff."""
    fig, ax = plt.subplots(figsize=(5.4, 3.2), facecolor=DARK_BG)
    _style_dark_axes(ax)
    jury = exp.model_jury[::-1]
    labels = [
        row["display_name"]
        .replace("CommunityForensics", "CommForensics")
        .replace("ViT-Hamzenium", "Hamzenium")
        for row in jury
    ]
    vals = [row["p_fake"] * 100.0 for row in jury]
    colors = ["#ef4444" if row["p_fake"] >= threshold else "#22c55e" for row in jury]

    bars = ax.barh(labels, vals, color=colors, height=0.5, alpha=0.92)
    ax.axvline(threshold * 100.0, color="#f59e0b", linestyle="--", linewidth=1.8, label=f"Cutoff T={threshold:.0%}")
    ax.set_xlim(0, 122)
    ax.set_xlabel("Fake Score (%)", fontsize=9)
    ax.set_title(f"AI Jury Vote ({exp.consensus_label})", fontsize=10, fontweight="bold")
    leg = ax.legend(loc="lower right", fontsize=8, facecolor=DARK_PANEL, edgecolor=DARK_BORDER)
    for txt in leg.get_texts():
        txt.set_color(DARK_TEXT)
    for bar, v in zip(bars, vals):
        ax.text(
            min(v + 2.5, 103.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.1f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=DARK_TEXT,
        )
    fig.tight_layout()
    return fig


def create_zones_figure(exp: FaceExplanation) -> plt.Figure:
    """Create dark-themed horizontal Facial Region Focus & Clarity breakdown chart."""
    fig, ax = plt.subplots(figsize=(5.4, 3.2), facecolor=DARK_BG)
    _style_dark_axes(ax)
    zones = list(ZONE_ORDER)[::-1]
    vals = [exp.zone_shares.get(z, 0.0) for z in zones]
    short_names = [z.replace("Outer Edge / Background", "Outer Edge") for z in zones]
    colors = ["#f59e0b" if z.startswith("Outer") and exp.zone_shares.get(z, 0.0) > 42.0 else "#38bdf8" for z in zones]

    bars = ax.barh(short_names, vals, color=colors, height=0.5, alpha=0.92)
    ax.set_xlim(0, 84)
    ax.set_xlabel("Focus Share (%)", fontsize=9)
    ax.set_title(f"{exp.focus_status} | {exp.clarity_label}", fontsize=9.0, fontweight="bold")
    for bar, v in zip(bars, vals):
        ax.text(
            min(v + 1.8, 72.0),
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.0f}%",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=DARK_TEXT,
        )
    fig.tight_layout()
    return fig


def create_timeline_figure(result: DetectionResult, exp: FaceExplanation) -> plt.Figure:
    """Create dark-themed 16-frame video suspicion timeline chart."""
    fig, ax = plt.subplots(figsize=(10.8, 3.2), facecolor=DARK_BG)
    _style_dark_axes(ax)
    ax.grid(True, color=DARK_BORDER, alpha=0.55, linestyle=":")
    f_nums = [row["frame_index"] for row in result.frame_timeline]
    f_probs = [row["p_fake"] * 100.0 for row in result.frame_timeline]
    ax.plot(f_nums, f_probs, marker="o", linewidth=2.2, color="#38bdf8", label="Frame Score (max face)")
    ax.axhline(result.t_safe_real * 100.0, color="#22c55e", linestyle="--", linewidth=1.2, label=f"Safe Real ({result.t_safe_real:.1%})")
    ax.axhline(result.threshold * 100.0, color="#f59e0b", linestyle="-", linewidth=1.6, label=f"Cutoff T ({result.threshold:.1%})")
    ax.axhline(result.t_safe_fake * 100.0, color="#ef4444", linestyle="--", linewidth=1.2, label=f"High-Conf Fake ({result.t_safe_fake:.1%})")
    if exp.frame_index is not None and exp.target_face is not None:
        ax.scatter([exp.frame_index], [exp.target_face.p_fake * 100.0], color="#ef4444", s=100, zorder=5, label="Peak Frame")
    ax.set_ylim(-4, 106)
    ax.set_xlabel(f"Sampled Frame Index ({len(f_nums)} frames, video score = {(result.p_fake or 0.0):.1%})", color=DARK_MUTED)
    ax.set_ylabel("Fake Score (%)", color=DARK_MUTED)
    ax.set_title("Frame-by-Frame Suspicion Across Video", fontsize=10.5, fontweight="bold")
    leg = ax.legend(loc="lower right", ncol=5, fontsize=8, facecolor=DARK_PANEL, edgecolor=DARK_BORDER)
    for txt in leg.get_texts():
        txt.set_color(DARK_TEXT)
    fig.tight_layout()
    return fig
