"""Drop-in Streamlit video-screening tab for the application."""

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


def _render_timeline(timeline_df: pd.DataFrame) -> None:
    """Plot uncalibrated scores on a fixed 0–100% scale without interpolating gaps."""
    st.markdown("**Suspicion Timeline**")
    if timeline_df.empty:
        st.info("No sampled frames are available to plot.")
        return

    chart_df = timeline_df.copy()
    chart_df["fake_pct"] = pd.to_numeric(
        chart_df["fake_prob"], errors="coerce"
    ) * 100.0
    chart_df["segment"] = (~chart_df["has_face"]).cumsum()
    timestamp_min = float(chart_df["timestamp_sec"].min())
    timestamp_max = float(chart_df["timestamp_sec"].max())
    if timestamp_min == timestamp_max:
        timestamp_max = timestamp_min + 1.0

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

    base = alt.Chart(chart_df).encode(x=x, y=y)
    line = base.mark_line(color="#6366F1", strokeWidth=2).encode(
        detail="segment:N",
        order="timestamp_sec:Q",
    )
    points = base.mark_circle(size=65, color="#6366F1").encode(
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
            "boundary": ["Likely real boundary", "Likely fake boundary"],
            "color": ["#16A34A", "#DC2626"],
        }
    )
    rules = alt.Chart(thresholds).mark_rule(strokeDash=[6, 4]).encode(
        y=alt.Y(
            "threshold:Q",
            title="Fake score (%)",
            scale=alt.Scale(domain=[0, 100], nice=False),
        ),
        color=alt.Color("color:N", scale=None, legend=None),
        tooltip=[
            alt.Tooltip("boundary:N", title="Threshold"),
            alt.Tooltip("threshold:Q", title="Fake score (%)"),
        ],
    )

    chart = (rules + line + points).properties(height=175)
    st.altair_chart(chart, width="stretch")
    st.caption(
        "Green dashed: 35% · Red dashed: 65% · Gaps: no face detected. "
        "Scores are uncalibrated frame-level screening signals."
    )


def _render_preview(video_bytes: bytes, extension: str) -> None:
    """Keep landscape and portrait previews compact within the video tab."""
    st.html(
        """
        <style>
        .st-key-week3a_preview video {
            max-height: 220px !important;
            max-width: 100%;
            object-fit: contain;
        }
        .st-key-week3a_faces img {
            max-height: 120px;
            max-width: 100%;
            object-fit: contain;
        }
        </style>
        """
    )
    with st.container(key="week3a_preview", gap="xsmall"):
        st.markdown("**Video Preview**")
        st.video(
            video_bytes,
            format=_MIME_TYPES.get(extension, "video/mp4"),
            width=300,
        )


def _render_summary(result: dict[str, Any]) -> None:
    """Display the verdict, four primary KPIs, and peak override alerts."""
    summary = result["summary"]
    mean = summary["mean_fake_prob"]
    peak = summary["max_fake_prob"]
    verdict = summary["overall_verdict"]
    st.markdown("**Screening Summary**")

    if mean is None or summary.get("insufficient_faces", False):
        st.warning(verdict)
    elif summary["peak_warning"] and mean <= REAL_THRESHOLD:
        st.warning(
            "Low average score, but a suspicious frame was detected. "
            "Manual review recommended."
        )
    elif mean >= FAKE_THRESHOLD:
        st.error(verdict)
    elif mean <= REAL_THRESHOLD:
        st.success(verdict)
    else:
        st.warning(verdict)

    if summary["peak_warning"] and peak is not None:
        st.warning(
            f"Peak alert: {_percentage(peak)} (≥ {PEAK_THRESHOLD:.0%}). "
            "Review the highest-scoring frames below."
        )

    avg_col, peak_col = st.columns(2, gap="small")
    avg_col.metric("Avg Fake Score", _percentage(mean))
    peak_col.metric("Peak Fake Score", _percentage(peak))

    frames_col, suspicious_col = st.columns(2, gap="small")
    frames_col.metric(
        "Frames Analyzed",
        f"{summary['frames_with_faces']}/{len(result['timeline'])}",
        help="Frames with a classified face / sampled frames.",
    )
    suspicious_col.metric(
        "Suspicious Frames",
        str(summary["suspicious_frame_count"]),
        help="Scored frames at or above 65%.",
    )
    st.caption(
        f"Min fake score: {_percentage(summary['min_fake_prob'])} · "
        f"Suspicious share: {_percentage(summary['suspicious_frame_ratio'])} "
        "of scored frames"
    )


def _render_metadata(metadata: dict[str, Any]) -> None:
    st.caption(
        f"{metadata['duration_sec']:.1f} s · "
        f"{metadata['fps']:.1f} FPS · "
        f"{metadata['total_frames']:,} total frames · "
        f"{metadata['sampled_frames']} sampled"
    )


def _render_details(result: dict[str, Any], filename: str) -> None:
    timeline_df = pd.DataFrame(result["timeline"], columns=TIMELINE_COLUMNS)
    _render_timeline(timeline_df)

    title_col, download_col = st.columns([2, 1], vertical_alignment="center")
    title_col.markdown("**Top 3 Most Suspicious Faces**")
    download_col.download_button(
        "Download CSV",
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
        with st.container(key="week3a_faces", gap="xsmall"):
            for column, face in zip(st.columns(3, gap="small"), top_faces):
                with column:
                    with st.container(width=144, gap="xsmall"):
                        st.image(face["crop"], width="stretch")
                        st.caption(
                            f"{face['timestamp_sec']:.2f} s · "
                            f"Fake score: {_percentage(face['fake_prob'])}"
                        )

    st.caption(
        "Frame-level scores are uncalibrated screening signals, not proof. "
        "Only the highest-confidence face per sampled frame is analyzed; "
        "audio sync and edits between sampled frames are not evaluated."
    )


def render_video_tab(
    extractor: FaceExtractor,
    detector: DeepfakeDetector,
    crop_padding: float,
    get_verdict_fn: Callable[[float], Any] | None = None,
) -> None:
    """Render the video-screening tab; run inference only on an explicit button click."""
    del get_verdict_fn  # Verdict is computed cleanly inside VideoAnalyzer._summarize().
    with st.container(key="week3a_video_dashboard", gap="small"):
        upload_col, control_col = st.columns([3, 2], gap="small")
        with upload_col:
            upload = st.file_uploader(
                "Upload a video",
                type=["mp4", "mov", "avi"],
                key="week3a_video_upload",
            )
            st.caption(
                "Limits: ≤ 25 MB, ≤ 30 s, up to Full HD (1920×1080). "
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
                disabled=upload is None,
                key="week3a_video_analyze",
                width="stretch",
            )

        if upload is None:
            st.session_state.pop(_STATE_KEY, None)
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

        preview_col, summary_col = st.columns([2, 3], gap="medium")
        with preview_col:
            _render_preview(video_bytes, extension)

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

        if saved is None:
            summary_col.info(
                "Click Analyze Video to run frame-level screening with the current settings."
            )
            return

        result = saved["result"]
        with preview_col:
            _render_metadata(result["metadata"])
        with summary_col:
            _render_summary(result)
        _render_details(result, upload.name)