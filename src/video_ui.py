"""Dark forensic Streamlit video-screening tab."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import altair as alt
import cv2
import pandas as pd
import streamlit as st

from .video_analyzer import (
    FAKE_THRESHOLD,
    PEAK_THRESHOLD,
    REAL_THRESHOLD,
    TIMELINE_COLUMNS,
    VideoAnalyzer,
)
from .week3b_ui import assessment, heading, icon, note, ready_panel, source_panels

if TYPE_CHECKING:
    from .detector import DeepfakeDetector
    from .face_extractor import FaceExtractor

_STATE_KEY = "week3a_video_analysis"
_MAX_VIDEO_BYTES = 25 * 1024 * 1024  # 25 MB
_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".avi": "video/x-msvideo",
}


def _percentage(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1%}"


def _run_analysis(
    video_bytes: bytes,
    extension: str,
    extractor: FaceExtractor,
    detector: DeepfakeDetector,
    max_frames: int,
    crop_padding: float,
) -> dict[str, Any]:
    """Write a closed temporary file for OpenCV and clean up on every exit."""
    if len(video_bytes) > _MAX_VIDEO_BYTES or extension not in _MIME_TYPES or not 4 <= max_frames <= 12:
        raise ValueError("Unsupported clip or sample size")
    temp_path: str | None = None
    progress = st.progress(0.0, text="Validating video & extracting sampled faces…")

    def update_progress(current: int, total: int) -> None:
        fraction = current / total if total else 0.0
        progress.progress(
            fraction,
            text=f"Classifying sampled frames: {current}/{total}",
        )

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as temp:
            temp_path = temp.name
            temp.write(video_bytes)

        # Check container limits even on versions of the extractor without validation.
        cap = cv2.VideoCapture(temp_path)
        try:
            fps, count, width, height = [
                cap.get(prop)
                for prop in (
                    cv2.CAP_PROP_FPS,
                    cv2.CAP_PROP_FRAME_COUNT,
                    cv2.CAP_PROP_FRAME_WIDTH,
                    cv2.CAP_PROP_FRAME_HEIGHT,
                )
            ]
            if (
                not cap.isOpened()
                or not all(math.isfinite(n) and n > 0 for n in (fps, count, width, height))
                or count / fps > 30
                or width * height > 1920 * 1080
                or max_frames > 12
            ):
                raise ValueError("Unsupported clip metadata or limits")
        finally:
            cap.release()
        result = VideoAnalyzer().analyze_video(
            temp_path,
            extractor,
            detector,
            max_frames=max_frames,
            padding=crop_padding,
            progress_callback=update_progress,
        )
        for face in result["top_suspicious_faces"]:
            face["crop"].thumbnail((420, 420))
        progress.progress(1.0, text="Analysis complete.")
        return result
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            except OSError:
                logging.exception("Could not remove temporary video file")
        progress.empty()


def _render_timeline(timeline_df: pd.DataFrame) -> None:
    """Use the full sample window. Never interpolate across an unscored frame."""
    if timeline_df.empty:
        st.info("No sampled frames are available to plot.")
        return

    chart_df = timeline_df.sort_values("timestamp_sec").copy()
    chart_df["fake_pct"] = pd.to_numeric(chart_df["fake_prob"], errors="coerce") * 100.0
    missing = ~chart_df["has_face"].fillna(False).astype(bool) | chart_df["fake_pct"].isna()
    chart_df["segment"] = missing.cumsum()
    scored = chart_df.loc[~missing]
    if scored.empty:
        st.info("No faces were detected in the sampled frames to plot.")
        return

    start = float(chart_df["timestamp_sec"].min())
    end = float(chart_df["timestamp_sec"].max())
    if start == end:
        end = start + 1.0

    x = alt.X(
        "timestamp_sec:Q",
        title="Time (seconds)",
        axis=alt.Axis(tickCount=6, grid=False, labelOverlap=True),
        scale=alt.Scale(domain=[start, end], nice=False, padding=6),
    )
    y = alt.Y(
        "fake_pct:Q",
        title="Fake Score (%)",
        scale=alt.Scale(domain=[0, 100], nice=False),
        axis=alt.Axis(values=[0, 25, 50, 75, 100]),
    )
    boundaries = [
        ("Real", REAL_THRESHOLD, "#69e1b2"),
        ("Fake", FAKE_THRESHOLD, "#ff879b"),
        ("Peak alert", PEAK_THRESHOLD, "#ffc675"),
    ]
    legend = "".join(
        f'<span class="flex"><i style="--line:{color}"></i>{name} {value:.0%}</span>'
        for name, value, color in boundaries
    )
    st.html(f'<div class="tf"><div class="legend">{legend}</div></div>')
    thresholds = pd.DataFrame(
        [
            {"boundary": name, "threshold": value * 100, "color": color}
            for name, value, color in boundaries
        ]
    )
    rules = (
        alt.Chart(thresholds)
        .mark_rule(strokeDash=[5, 5], strokeWidth=1.25)
        .encode(
            y=alt.Y(
                "threshold:Q", title="Fake Score (%)", scale=alt.Scale(domain=[0, 100], nice=False)
            ),
            color=alt.Color("color:N", scale=None, legend=None),
            tooltip=[
                alt.Tooltip("boundary:N", title="Threshold"),
                alt.Tooltip("threshold:Q", title="Fake Score (%)"),
            ],
        )
    )

    base = alt.Chart(scored).encode(x=x, y=y)
    area = base.mark_area(color="#51e1d0", opacity=0.09).encode(
        y=alt.Y(
            "fake_pct:Q",
            title="Fake Score (%)",
            stack=None,
            scale=alt.Scale(domain=[0, 100], nice=False),
        ),
        detail="segment:N",
        order="timestamp_sec:Q",
    )
    line = base.mark_line(color="#51e1d0", strokeWidth=2.5).encode(
        detail="segment:N",
        order="timestamp_sec:Q",
    )
    time_tip = [
        alt.Tooltip("frame_index:Q", title="Frame"),
        alt.Tooltip("timestamp_sec:Q", title="Time (s)", format=".2f"),
    ]
    points = base.mark_circle(size=98, stroke="#0a0e15", strokeWidth=1.8, opacity=1).encode(
        color=alt.condition(
            alt.datum.fake_pct >= PEAK_THRESHOLD * 100,
            alt.value("#ffc675"),
            alt.value("#9ef9ee"),
        ),
        tooltip=time_tip
        + [
            alt.Tooltip("fake_pct:Q", title="Fake Score (%)", format=".1f"),
            alt.Tooltip("face_confidence:Q", title="Face confidence", format=".1%"),
        ],
    )
    layers = [area, rules, line, points]
    if missing.any():
        # A vertical guide has no y value, so missing evidence cannot look like 0%.
        gaps = (
            alt.Chart(chart_df.loc[missing])
            .mark_rule(
                stroke="#77869c",
                strokeDash=[2, 5],
                strokeWidth=1,
            )
            .encode(x=x, tooltip=time_tip)
        )
        layers.append(gaps)

    chart = (
        alt.layer(*layers)
        .properties(height=238, background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            labelColor="#b3c3d6",
            titleColor="#c0ccdb",
            titlePadding=12,
            labelPadding=7,
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight="normal",
            gridColor="#263443",
            domainColor="#354255",
            tickColor="#354255",
        )
    )
    st.altair_chart(
        chart,
        width="stretch",
        theme=None,
        alt="Uncalibrated Fake Score by timestamp, with gaps for unscored frames.",
    )
    st.caption(
        "Each dot is a scored frame. Gaps and vertical guides mark unscored samples. "
        "Hover over a dot for the timestamp, Fake Score and face confidence."
    )


def _render_preview(video_bytes: bytes, extension: str) -> None:
    heading("smart_display", "Clip preview")
    st.video(video_bytes, format=_MIME_TYPES.get(extension, "video/mp4"), width="stretch")


def _render_summary(result: dict[str, Any]) -> None:
    summary = result["summary"]
    mean = summary["mean_fake_prob"]
    peak = summary["max_fake_prob"]
    verdict = summary["overall_verdict"]
    alert = peak is not None and peak >= PEAK_THRESHOLD
    tone = "review"
    if mean is None or summary.get("insufficient_faces", False):
        verdict = "Insufficient face evidence · Unable to assess"
    elif alert and mean <= REAL_THRESHOLD:
        verdict = "Manual review recommended · Low average with a high peak"
    elif mean >= FAKE_THRESHOLD:
        tone = "bad"
    elif mean <= REAL_THRESHOLD:
        tone = "good"

    heading("analytics", "Screening summary", "Uncalibrated")
    assessment(
        verdict,
        tone,
        [
            ("Mean Fake Score", _percentage(mean)),
            ("Peak Fake Score", _percentage(peak)),
            ("Scored / sampled", f"{summary['frames_with_faces']}/{len(result['timeline'])}"),
            (f"Frames ≥ {FAKE_THRESHOLD:.0%}", str(summary["suspicious_frame_count"])),
        ],
    )
    if alert:
        st.html(f"""
          <div class="tf"><div class="alert" role="status">
            <div class="flex">{icon("warning")}<b>Peak alert · {_percentage(peak)} (≥ {PEAK_THRESHOLD:.0%})</b></div>
            <small>Inspect the highest-scoring frames even if the average is low.</small>
          </div></div>""")
    st.caption(
        f"Minimum Fake Score {_percentage(summary['min_fake_prob'])} · "
        f"Suspicious share {_percentage(summary['suspicious_frame_ratio'])} of scored frames"
    )


def _render_metadata(metadata: dict[str, Any]) -> None:
    st.html(f"""
      <div class="tf"><div class="chips">
        <span class="chip">{metadata["duration_sec"]:.1f} s</span>
        <span class="chip">{metadata["fps"]:.1f} FPS</span>
        <span class="chip">{metadata["total_frames"]:,} frames</span>
        <span class="chip">{metadata["sampled_frames"]} sampled</span>
      </div></div>""")


def _render_details(result: dict[str, Any], filename: str) -> None:
    # Export the original backend columns, including rows without a face.
    timeline_df = pd.DataFrame(result["timeline"], columns=TIMELINE_COLUMNS)
    with st.container(key="graph"):
        with st.container(
            horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
        ):
            with st.container(width="content"):
                heading("timeline", "Fake Score timeline")
            st.download_button(
                "Download CSV",
                icon=":material/download:",
                data=timeline_df.to_csv(index=False, na_rep="").encode("utf-8"),
                file_name=f"{Path(filename).stem}_timeline.csv",
                mime="text/csv",
                key="week3a_video_download",
                on_click="ignore",
            )
        _render_timeline(timeline_df)

    with st.container(key="gallery"):
        heading("burst_mode", "Top 3 highest-scoring frames")
        top_faces = result["top_suspicious_faces"][:3]
        if not top_faces:
            st.info("No face crops were available for review.")
        else:
            cols = st.columns(len(top_faces), gap="small")
            for idx, (column, face) in enumerate(zip(cols, top_faces, strict=True), start=1):
                with column:
                    p = float(face["fake_prob"])
                    tone = "bad" if p >= FAKE_THRESHOLD else "good" if p <= REAL_THRESHOLD else "review"
                    st.image(face["crop"], width="stretch")
                    st.html(f"""
                      <div class="tf"><div class="rank split {tone}">
                        <b>#{idx} · {face["timestamp_sec"]:.2f} s</b>
                        <span class="score">Fake Score {p:.1%}</span>
                      </div></div>""")
        st.caption(
            "Tamarillo performed well on modern synthetic imagery in the image benchmark. "
            "That benchmark does not validate video-level detection."
        )


def render_video_tab(
    extractor: FaceExtractor,
    detector: DeepfakeDetector,
    crop_padding: float,
    get_verdict_fn: Callable[[float], Any] | None = None,
) -> None:
    """Frame-level screening only. A single explicit action runs the analyzer."""
    del get_verdict_fn
    upload_col, control_col = source_panels("week3a_video_upload", video=True)
    with upload_col:
        heading("movie", "Video source", "≤ 25 MB · ≤ 30 s")
        upload = st.file_uploader(
            "Upload a short clip for frame-level screening",
            type=["mp4", "mov", "avi"],
            key="week3a_video_upload",
            max_upload_size=25,
            label_visibility="collapsed",
        )
        st.caption("Up to Full HD (1920 × 1080). MP4 (H.264) works best for browser preview.")
    with control_col:
        max_frames = st.slider(
            "Frames to sample",
            min_value=4,
            max_value=12,
            value=8,
            step=2,
            key="week3a_video_frames",
        )
        analyze = st.button(
            "Analyze video",
            type="primary",
            icon=":material/play_arrow:",
            disabled=upload is None,
            key="week3a_video_analyze",
            width="stretch",
        )

    note(
        "Frame-level screening · Uncalibrated Fake Score",
        "Scores are screening signals, not proof. Tamarillo uses 0.40 padding and has limited "
        "sensitivity to traditional face-swaps. Audio sync and unsampled frames are excluded.",
    )
    if upload is None:
        st.session_state.pop(_STATE_KEY, None)
        return

    video_bytes = upload.getvalue()
    if len(video_bytes) > _MAX_VIDEO_BYTES:
        st.session_state.pop(_STATE_KEY, None)
        st.error("Video exceeds the 25 MB upload limit. Please upload a shorter or compressed clip.")
        return
    extension = Path(upload.name).suffix.lower()
    signature = (
        hashlib.sha256(video_bytes).hexdigest(),
        extension,
        id(extractor),
        id(detector),
        max_frames,
        float(crop_padding),
    )
    saved = st.session_state.get(_STATE_KEY)
    if saved is not None and saved["signature"] != signature:
        st.session_state.pop(_STATE_KEY, None)
        saved = None

    with st.container(key="video-results"):
        preview_col, summary_col = st.columns([1, 1.3], gap="small")
    with preview_col, st.container(key="player"):
        _render_preview(video_bytes, extension)
        metadata_slot = st.empty()

    if analyze:
        st.session_state.pop(_STATE_KEY, None)
        with summary_col:
            try:
                result = _run_analysis(
                    video_bytes,
                    extension,
                    extractor,
                    detector,
                    max_frames,
                    crop_padding,
                )
            except Exception:
                logging.exception("Video analysis failed")
                st.error(
                    "Video analysis could not be completed. "
                    "Use a valid MP4 (H.264) up to 30 seconds and Full HD."
                )
                return
        saved = {"signature": signature, "result": result}
        st.session_state[_STATE_KEY] = saved

    if saved is None:
        with summary_col, st.container(key="video-ready"):
            ready_panel(
                "Ready to screen",
                "Analyze video",
                f"sample {max_frames} frames using Tamarillo Small with 0.40 padding.",
            )
        return

    result = saved["result"]
    with metadata_slot.container():
        _render_metadata(result["metadata"])
    with summary_col, st.container(key="summary"):
        _render_summary(result)
    _render_details(result, upload.name)
