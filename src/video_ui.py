"""Dark forensic Streamlit video-screening tab."""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import altair as alt
import pandas as pd
import streamlit as st

from .video_analyzer import (
    FAKE_THRESHOLD,
    PEAK_THRESHOLD,
    REAL_THRESHOLD,
    TIMELINE_COLUMNS,
    VideoAnalyzer,
)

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

        result = VideoAnalyzer().analyze_video(
            temp_path,
            extractor,
            detector,
            max_frames=max_frames,
            padding=crop_padding,
            progress_callback=update_progress,
        )
        progress.progress(1.0, text="Analysis complete.")
        return result
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass
            except OSError:
                logging.warning("Could not remove temporary video file", exc_info=True)
        progress.empty()


def _render_video_empty_state() -> None:
    """Landing guide shown before a video is uploaded."""
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("##### :material/movie_filter: 1. Uniform Sampling")
            st.caption(
                "Samples **4–12 evenly spaced frames** across clips up to **30 seconds** "
                "(Full HD / 25 MB max) and tracks the highest-confidence face per frame."
            )
    with c2:
        with st.container(border=True):
            st.markdown("##### :material/speed: 2. CPU-Optimized Classifier")
            st.caption(
                "Runs **Tamarillo Small @ 0.40 padding** for fast CPU screening. Strong on "
                "modern synthetic imagery in our image benchmark, but limited sensitivity to legacy face-swaps."
            )
    with c3:
        with st.container(border=True):
            st.markdown("##### :material/ssid_chart: 3. Peak Alerts & Audit CSV")
            st.caption(
                "Flags isolated high-scoring frames (≥ 75%) even when the clip average looks low, "
                "surfaces the Top 3 crops, and exports the full per-frame timeline to CSV."
            )


def _render_timeline(timeline_df: pd.DataFrame) -> None:
    """Plot dark-mode uncalibrated frame scores on a fixed 0–100% scale."""
    st.markdown("##### :material/timeline: Suspicion Timeline")
    if timeline_df.empty:
        st.info("No sampled frames are available to plot.")
        return

    chart_df = timeline_df.copy()
    chart_df["fake_pct"] = pd.to_numeric(chart_df["fake_prob"], errors="coerce") * 100.0
    chart_df["segment"] = (~chart_df["has_face"]).cumsum()

    timestamp_min = float(chart_df["timestamp_sec"].min())
    timestamp_max = float(chart_df["timestamp_sec"].max())
    if timestamp_min == timestamp_max:
        timestamp_max = timestamp_min + 1.0

    plot_df = chart_df.dropna(subset=["fake_pct"])
    if plot_df.empty:
        st.info("No faces were detected in the sampled frames to plot.")
        return

    x = alt.X(
        "timestamp_sec:Q",
        title="Timestamp (seconds)",
        scale=alt.Scale(domain=[timestamp_min, timestamp_max], nice=False),
    )
    y = alt.Y(
        "fake_pct:Q",
        title="Fake score (%)",
        scale=alt.Scale(domain=[0, 100], nice=False),
        axis=alt.Axis(values=[0, 25, 50, 75, 100]),
    )

    base = alt.Chart(plot_df).encode(x=x, y=y)
    area = base.mark_area(color="#6366F1", opacity=0.18).encode(
        y=alt.Y("fake_pct:Q", stack=None, scale=alt.Scale(domain=[0, 100], nice=False)),
        detail="segment:N",
        order="timestamp_sec:Q",
    )
    line = base.mark_line(color="#818CF8", strokeWidth=2.5).encode(
        detail="segment:N",
        order="timestamp_sec:Q",
    )
    points = base.mark_circle(size=75, color="#A5B4FC", stroke="#0B1120", strokeWidth=1.5).encode(
        tooltip=[
            alt.Tooltip("frame_index:Q", title="Frame"),
            alt.Tooltip("timestamp_sec:Q", title="Time (s)", format=".2f"),
            alt.Tooltip("fake_pct:Q", title="Fake score (%)", format=".1f"),
            alt.Tooltip("label:N", title="Label"),
        ]
    )

    thresholds = pd.DataFrame(
        {
            "threshold": [REAL_THRESHOLD * 100, FAKE_THRESHOLD * 100],
            "boundary": ["Likely real boundary (35%)", "Likely fake boundary (65%)"],
            "color": ["#10B981", "#F43F5E"],
        }
    )
    rules = alt.Chart(thresholds).mark_rule(strokeDash=[6, 4], strokeWidth=1.5).encode(
        y=alt.Y("threshold:Q", scale=alt.Scale(domain=[0, 100], nice=False)),
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("boundary:N", title="Threshold"),
            alt.Tooltip("threshold:Q", title="Fake score (%)"),
        ],
    )

    chart = (
        (rules + area + line + points)
        .properties(height=210)
        .configure_view(stroke=None)
        .configure_axis(gridColor="#1E293B", domainColor="#334155", tickColor="#334155")
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Emerald dashed: 35% · Rose dashed: 65% · Gaps: no face detected. "
        "Scores are uncalibrated frame-level screening signals."
    )


def _render_preview(video_bytes: bytes, extension: str) -> None:
    """Keep landscape and portrait previews compact inside the video card."""
    st.html(
        """
        <style>
        .st-key-week3a_preview video {
            max-height: 250px !important;
            width: 100%;
            object-fit: contain;
            border-radius: 0.5rem;
            background: #020617;
        }
        </style>
        """
    )
    with st.container(key="week3a_preview", gap="xsmall"):
        st.markdown("##### :material/smart_display: Video Source")
        st.video(
            video_bytes,
            format=_MIME_TYPES.get(extension, "video/mp4"),
            width="stretch",
        )


def _render_summary(result: dict[str, Any]) -> None:
    """Display verdict banner, peak overrides, and 2x2 bordered KPIs."""
    summary = result["summary"]
    mean = summary["mean_fake_prob"]
    peak = summary["max_fake_prob"]
    verdict = summary["overall_verdict"]

    st.markdown("##### :material/analytics: Screening Summary")

    if mean is None or summary.get("insufficient_faces", False):
        st.warning(f"**Verdict:** {verdict}", icon=":material/gpp_maybe:")
    elif summary["peak_warning"] and mean <= REAL_THRESHOLD:
        st.warning(
            "**Manual Review Recommended:** Low average score, but a suspicious frame "
            "crossed the peak alert threshold.",
            icon=":material/warning:",
        )
    elif mean >= FAKE_THRESHOLD:
        st.error(f"**Verdict:** {verdict}", icon=":material/gpp_bad:")
    elif mean <= REAL_THRESHOLD:
        st.success(f"**Verdict:** {verdict}", icon=":material/gpp_good:")
    else:
        st.warning(f"**Verdict:** {verdict}", icon=":material/gpp_maybe:")

    if summary["peak_warning"] and peak is not None:
        st.warning(
            f"Peak alert: {_percentage(peak)} (≥ {PEAK_THRESHOLD:.0%}). "
            "Inspect the highest-scoring frames below.",
            icon=":material/priority_high:",
        )

    avg_col, peak_col = st.columns(2, gap="small")
    avg_col.metric("Avg Fake Score", _percentage(mean), border=True)
    peak_col.metric("Peak Fake Score", _percentage(peak), border=True)

    frames_col, suspicious_col = st.columns(2, gap="small")
    frames_col.metric(
        "Frames Analyzed",
        f"{summary['frames_with_faces']}/{len(result['timeline'])}",
        border=True,
        help="Frames with a classified face / sampled frames.",
    )
    suspicious_col.metric(
        "Suspicious Frames",
        str(summary["suspicious_frame_count"]),
        border=True,
        help="Scored frames at or above 65%.",
    )
    st.caption(
        f"Min fake score: {_percentage(summary['min_fake_prob'])} · "
        f"Suspicious share: {_percentage(summary['suspicious_frame_ratio'])} of scored frames"
    )


def _render_metadata(metadata: dict[str, Any]) -> None:
    st.markdown(
        f":gray-badge[{metadata['duration_sec']:.1f} s] "
        f":gray-badge[{metadata['fps']:.1f} FPS] "
        f":gray-badge[{metadata['total_frames']:,} frames] "
        f":blue-badge[{metadata['sampled_frames']} sampled]"
    )


def _render_details(result: dict[str, Any], filename: str) -> None:
    timeline_df = pd.DataFrame(result["timeline"], columns=TIMELINE_COLUMNS)

    with st.container(border=True):
        _render_timeline(timeline_df)

    with st.container(border=True):
        title_col, download_col = st.columns([3, 1.1], vertical_alignment="center")
        title_col.markdown("##### :material/burst_mode: Top 3 Highest-Scoring Frames")
        download_col.download_button(
            "Download CSV",
            icon=":material/download:",
            data=timeline_df.to_csv(index=False, na_rep="").encode("utf-8"),
            file_name=f"{Path(filename).stem}_timeline.csv",
            mime="text/csv",
            key="week3a_video_download",
            on_click="ignore",
            width="stretch",
        )

        top_faces = result["top_suspicious_faces"]
        if not top_faces:
            st.info("No face crops were available for review.")
        else:
            cols = st.columns(3, gap="medium")
            for idx, (column, face) in enumerate(zip(cols, top_faces), start=1):
                with column:
                    with st.container(border=True):
                        p = float(face["fake_prob"])
                        badge_color = "red" if p >= FAKE_THRESHOLD else "green" if p <= REAL_THRESHOLD else "orange"
                        st.markdown(
                            f"**#{idx} · {face['timestamp_sec']:.2f} s** "
                            f":{badge_color}-badge[{p:.1%} fake]"
                        )
                        st.image(face["crop"], width="stretch")

        st.caption(
            "Frame-level scores use Tamarillo @ 0.40 (uncalibrated screening signals, not proof). "
            "Strong on modern synthetic imagery in our image benchmark, but limited sensitivity to "
            "traditional face-swaps; audio sync and unsampled frames are not evaluated."
        )


def render_video_tab(
    extractor: FaceExtractor,
    detector: DeepfakeDetector,
    crop_padding: float,
    get_verdict_fn: Callable[[float], Any] | None = None,
) -> None:
    """Render the dark forensic video-screening tab."""
    del get_verdict_fn
    with st.container(key="week3a_video_dashboard", gap="small"):
        with st.container(border=True):
            upload_col, control_col = st.columns([2.6, 1.4], gap="medium", vertical_alignment="bottom")
            with upload_col:
                upload = st.file_uploader(
                    "Upload a short clip for frame-level screening",
                    type=["mp4", "mov", "avi"],
                    key="week3a_video_upload",
                )
                st.caption(
                    "Limits: ≤ 25 MB · ≤ 30 s · up to Full HD (1920×1080). "
                    "MP4 (H.264) works best for browser preview."
                )
            with control_col:
                max_frames = st.slider(
                    "Frames to Sample",
                    min_value=4,
                    max_value=12,
                    value=8,
                    step=2,
                    key="week3a_video_frames",
                )
                analyze = st.button(
                    "Analyze Video",
                    type="primary",
                    icon=":material/play_arrow:",
                    disabled=upload is None,
                    key="week3a_video_analyze",
                    width="stretch",
                )

        if upload is None:
            st.session_state.pop(_STATE_KEY, None)
            _render_video_empty_state()
            return

        video_bytes = upload.getvalue()
        if len(video_bytes) > _MAX_VIDEO_BYTES:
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

        preview_col, summary_col = st.columns([1.15, 1.55], gap="medium")
        with preview_col:
            with st.container(border=True):
                _render_preview(video_bytes, extension)
                if saved is not None:
                    _render_metadata(saved["result"]["metadata"])

        if analyze:
            st.session_state.pop(_STATE_KEY, None)
            with summary_col:
                with st.container(border=True):
                    try:
                        result = _run_analysis(
                            video_bytes,
                            extension,
                            extractor,
                            detector,
                            max_frames,
                            crop_padding,
                        )
                    except ValueError as exc:
                        st.error(str(exc))
                        return
                    except Exception:
                        logging.exception("Video analysis failed")
                        st.error(
                            "Video analysis could not be completed. "
                            "Please retry with a shorter MP4 (H.264) clip."
                        )
                        return

            saved = {"signature": signature, "result": result}
            st.session_state[_STATE_KEY] = saved
            st.rerun()

        if saved is None:
            with summary_col:
                with st.container(border=True):
                    st.markdown("##### Ready to Screen")
                    st.info(
                        f"Click **Analyze Video** above to sample **{max_frames} frames** "
                        "using Tamarillo Small @ 0.40.",
                        icon=":material/play_circle:",
                    )
                    st.caption(
                        "Note: Video screening prioritizes CPU responsiveness and modern synthetic "
                        "imagery; traditional face-swaps may be missed."
                    )
            return

        result = saved["result"]
        with summary_col:
            with st.container(border=True):
                _render_summary(result)
        _render_details(result, upload.name)