"""Streamlit web application for image and video deepfake detection."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import pandas as pd
from PIL import Image
import streamlit as st

from src.detector import (
    DEFAULT_PRIMARY_MODEL,
    DEFAULT_SECONDARY_MODEL,
    DeepfakeDetector,
    MODEL_REGISTRY,
)
from src.face_detector import FaceExtractor
from src.pipeline import DeepfakeAnalyzer, ImageAnalysisResult, VideoAnalysisResult

st.set_page_config(
    page_title="Deepfake Detector | Image & Video Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading pre-trained model weights...")
def get_cached_detector(model_key: str) -> DeepfakeDetector:
    detector = DeepfakeDetector(model_key=model_key)
    detector.load()
    return detector


def build_analyzer(
    model_keys: list[str],
    backend: str,
    margin_ratio: float,
    threshold: float,
) -> DeepfakeAnalyzer:
    detectors = {}
    for key in model_keys:
        det = get_cached_detector(key)
        det.threshold = threshold
        detectors[key] = det
    extractor = FaceExtractor(backend=backend, margin_ratio=margin_ratio)
    return DeepfakeAnalyzer(
        model_keys=model_keys,
        face_extractor=extractor,
        detectors=detectors,
        threshold=threshold,
    )


def render_verdict_banner(verdict: str, fake_prob: float) -> None:
    confidence_pct = fake_prob * 100.0
    if verdict == "Fake":
        st.error(f"Verdict: Likely Manipulated / AI-Generated ({confidence_pct:.1f}% fake score)")
    elif verdict == "Real":
        st.success(f"Verdict: Likely Authentic ({(1.0 - fake_prob) * 100.0:.1f}% real confidence)")
    else:
        st.warning("No face detected in the uploaded media.")


def render_image_results(result: ImageAnalysisResult, original: Image.Image) -> None:
    render_verdict_banner(result.verdict, result.fake_probability)

    if result.used_full_frame_fallback:
        st.info(
            "No face bounding box was detected, so the full frame was scored as a fallback. "
            "Results are more reliable on clear frontal or near-frontal faces."
        )

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Input Image")
        st.image(original, width="stretch")
    with col_ann:
        st.subheader("Annotated Detections")
        st.image(result.annotated_image, width="stretch")

    if not result.faces:
        return

    if result.model_summaries:
        st.subheader("Model Breakdown")
        summary_rows = []
        for model_key, score in result.model_summaries.items():
            cfg = MODEL_REGISTRY.get(model_key)
            summary_rows.append(
                {
                    "Model": cfg.display_name if cfg else model_key,
                    "Architecture": cfg.architecture if cfg else "Custom",
                    "Fake Probability": f"{score * 100:.1f}%",
                    "Real Probability": f"{(1.0 - score) * 100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    st.subheader(f"Detected Face Crops ({len(result.faces)})")
    for face in result.faces:
        with st.expander(
            f"Face {face.face_index + 1} — {face.verdict} ({face.fake_probability * 100:.1f}% fake) "
            f"[{face.backend}]",
            expanded=(face.face_index == 0),
        ):
            left, mid, right = st.columns([1, 1.3, 1])
            with left:
                st.image(face.crop, caption="Padded face crop", width="stretch")
            with mid:
                rows = [
                    {
                        "Classifier": pred.model_name,
                        "Verdict": pred.label,
                        "Fake (%)": round(pred.fake_probability * 100, 1),
                        "Real (%)": round(pred.real_probability * 100, 1),
                        "Raw Labels": ", ".join(f"{k}: {v:.2f}" for k, v in pred.raw_scores.items()),
                    }
                    for pred in face.predictions.values()
                ]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            with right:
                if face.forensics is not None:
                    st.image(
                        face.forensics.spectrum_image,
                        caption="2D FFT log-magnitude spectrum",
                        width="stretch",
                    )
                    st.caption(
                        f"High-freq energy ratio: `{face.forensics.high_freq_ratio:.3f}` | "
                        f"Center/border sharpness: `{face.forensics.boundary_sharpness_ratio:.2f}` | "
                        f"Noise residual std: `{face.forensics.noise_residual_std:.2f}`"
                    )


def render_video_results(result: VideoAnalysisResult) -> None:
    render_verdict_banner(result.verdict, result.fake_probability)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Aggregated Fake Score", f"{result.fake_probability * 100:.1f}%")
    m2.metric("Frames with Face", f"{result.analyzed_frame_count} / {result.sampled_frame_count}")
    m3.metric("Clip Duration", f"{result.metadata.duration_seconds:.1f}s")
    m4.metric("Aggregation Mode", result.aggregation_mode)

    if result.model_summaries:
        summary_rows = []
        for model_key, score in result.model_summaries.items():
            cfg = MODEL_REGISTRY.get(model_key)
            summary_rows.append(
                {
                    "Model": cfg.display_name if cfg else model_key,
                    "Aggregated Fake (%)": round(score * 100, 1),
                    "Aggregated Real (%)": round((1.0 - score) * 100, 1),
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    chart_rows = []
    for fr in result.frame_results:
        if fr.fake_probability is None:
            continue
        row: dict[str, float] = {
            "Timestamp (s)": fr.timestamp_seconds,
            "Ensemble": round(fr.fake_probability * 100, 1),
        }
        for model_key, pred in fr.predictions.items():
            row[pred.model_name] = round(pred.fake_probability * 100, 1)
        chart_rows.append(row)

    if chart_rows:
        st.subheader("Frame-by-Frame Suspicion Timeline (%)")
        df_chart = pd.DataFrame(chart_rows).set_index("Timestamp (s)")
        st.line_chart(df_chart)

    if result.top_suspicious_frames:
        st.subheader("Top Suspicious Frames")
        cols = st.columns(min(4, len(result.top_suspicious_frames)))
        for idx, fr in enumerate(result.top_suspicious_frames):
            with cols[idx]:
                st.image(
                    fr.annotated_frame,
                    caption=(
                        f"t={fr.timestamp_seconds:.2f}s (frame {fr.frame_index}) — "
                        f"{(fr.fake_probability or 0.0) * 100:.1f}% fake"
                    ),
                    width="stretch",
                )

    table_rows = [
        {
            "Frame": fr.frame_index,
            "Timestamp (s)": fr.timestamp_seconds,
            "Backend": fr.backend,
            "Verdict": fr.verdict,
            "Fake (%)": round(fr.fake_probability * 100, 1) if fr.fake_probability is not None else None,
        }
        for fr in result.frame_results
    ]
    with st.expander("All Sampled Frames"):
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    export_payload = {
        "verdict": result.verdict,
        "fake_probability": result.fake_probability,
        "aggregation_mode": result.aggregation_mode,
        "metadata": result.metadata.__dict__,
        "model_summaries": result.model_summaries,
        "frames": table_rows,
    }
    st.download_button(
        "Download JSON Report",
        data=json.dumps(export_payload, indent=2),
        file_name="video_deepfake_report.json",
        mime="application/json",
    )


def main() -> None:
    st.title("Deepfake Detection — Image & Video Analyzer")
    st.caption(
        "Face extraction, dual-backbone classification (CommunityForensics ViT vs. SigLIP2), "
        "temporal video aggregation, and frequency-domain diagnostics."
    )

    with st.sidebar:
        st.header("Analysis Settings")
        comparison_mode = st.radio(
            "Model Mode",
            options=["Compare Both (ViT + SigLIP2)", "Single Model"],
            index=0,
        )
        if comparison_mode == "Compare Both (ViT + SigLIP2)":
            selected_models = [DEFAULT_PRIMARY_MODEL, DEFAULT_SECONDARY_MODEL]
        else:
            choice = st.selectbox(
                "Classifier",
                options=list(MODEL_REGISTRY.keys()),
                format_func=lambda k: MODEL_REGISTRY[k].display_name,
            )
            selected_models = [choice]

        face_backend = st.selectbox(
            "Face Detector Backend",
            options=["auto", "mediapipe", "haar"],
            help="'auto' uses MediaPipe first and falls back to OpenCV Haar cascades.",
        )
        margin_ratio = st.slider("Face Crop Padding", min_value=0.0, max_value=0.5, value=0.35, step=0.05)
        threshold = st.slider("Fake Decision Threshold", min_value=0.3, max_value=0.7, value=0.5, step=0.05)
        fallback_full = st.checkbox("Fallback to full frame if no face found", value=True)

        st.divider()
        st.subheader("Video Options")
        num_frames = st.slider("Sampled Frames", min_value=4, max_value=32, value=12, step=2)
        agg_mode = st.selectbox("Temporal Aggregation", options=["top_k_mean", "mean", "max"], index=0)

    tab_img, tab_vid, tab_docs = st.tabs(["Image Analyzer", "Video Analyzer", "Models & Limitations"])

    with tab_img:
        uploaded_image = st.file_uploader(
            "Upload a face photo or suspected AI-manipulated image",
            type=["jpg", "jpeg", "png", "webp"],
        )
        if uploaded_image is not None:
            try:
                image = Image.open(uploaded_image).convert("RGB")
                with st.spinner("Extracting faces and running classification..."):
                    analyzer = build_analyzer(
                        selected_models,
                        backend=face_backend,
                        margin_ratio=margin_ratio,
                        threshold=threshold,
                    )
                    result = analyzer.analyze_image(
                        image,
                        largest_only=False,
                        fallback_to_full_frame=fallback_full,
                        include_forensics=True,
                    )
                render_image_results(result, image)
            except Exception as exc:
                st.error(f"Could not analyze the uploaded image: {exc}")

    with tab_vid:
        uploaded_video = st.file_uploader(
            "Upload a short video clip (MP4, MOV, AVI, WebM)",
            type=["mp4", "mov", "avi", "webm"],
        )
        if uploaded_video is not None:
            st.video(uploaded_video)
            if st.button("Analyze Video", type="primary"):
                suffix = Path(uploaded_video.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_video.getbuffer())
                    tmp_path = Path(tmp.name)

                try:
                    with st.spinner("Sampling video frames and scoring detected faces..."):
                        analyzer = build_analyzer(
                            selected_models,
                            backend=face_backend,
                            margin_ratio=margin_ratio,
                            threshold=threshold,
                        )
                        vid_result = analyzer.analyze_video(
                            tmp_path,
                            num_frames=num_frames,
                            aggregation_mode=agg_mode,
                            fallback_to_full_frame=fallback_full,
                        )
                    render_video_results(vid_result)
                except Exception as exc:
                    st.error(f"Video analysis failed: {exc}")
                finally:
                    tmp_path.unlink(missing_ok=True)

    with tab_docs:
        st.subheader("Registered Models")
        model_rows = [
            {
                "Key": cfg.key,
                "Name": cfg.display_name,
                "HuggingFace Repo": cfg.repo_id,
                "Backbone": cfg.architecture,
                "Notes": cfg.notes,
            }
            for cfg in MODEL_REGISTRY.values()
        ]
        st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")
        st.markdown(
            """
            **Known Failure Modes & Notes**
            - Heavy JPEG re-compression (common on social media platforms) can degrade facial texture and trigger false positives.
            - Aggressive smoothing/beauty filters or extreme side-profile angles reduce face detector recall and confidence.
            - The 2D FFT spectrum and Laplacian boundary sharpness numbers are auxiliary visual diagnostics, not standalone verdicts.
            """
        )


if __name__ == "__main__":
    main()
