"""Streamlit web application for image and video deepfake detection."""

from __future__ import annotations

import hashlib
import io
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
from src.face_detector import FaceExtractor, open_rgb_image
from src.pipeline import DeepfakeAnalyzer, ImageAnalysisResult, VideoAnalysisResult
from src.video_utils import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

st.set_page_config(
    page_title="Deepfake Detector | Image and Video Analyzer",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_styles() -> None:
    """Apply subtle frosted-glass styling over a soft slate/ice-teal backdrop."""
    st.markdown(
        """
        <style>
        .stApp {
            background: linear-gradient(155deg, #F4F7FA 0%, #E9F0F5 100%);
            color: #0F172A;
        }
        [data-testid="stHeader"] {
            background: transparent;
        }
        [data-testid="stSidebar"] > div:first-child {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border-right: 1px solid rgba(15, 23, 42, 0.08);
        }
        [data-testid="stMetric"],
        [data-testid="stExpander"],
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 14px;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetric"] {
            padding: 0.85rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
        }
        [data-testid="stTabs"] [role="tablist"] {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 14px;
            padding: 0.3rem 0.5rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
            gap: 0.4rem;
        }
        [data-testid="stTabs"] [role="tab"] {
            color: #475569;
            border-radius: 10px;
            padding: 0.4rem 0.85rem;
        }
        [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            color: #0F172A;
            font-weight: 600;
            background: rgba(15, 118, 110, 0.1);
        }
        .app-header {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(15, 23, 42, 0.08);
            border-radius: 14px;
            box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
            padding: 1.15rem 1.35rem;
            margin-bottom: 1rem;
        }
        .app-header h1 {
            margin: 0 0 0.25rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.015em;
        }
        .app-header p {
            margin: 0;
            color: #475569;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading pre-trained model weights...")
def get_cached_detector(model_key: str) -> DeepfakeDetector:
    detector = DeepfakeDetector(model_key=model_key)
    detector.load()
    return detector


@st.cache_resource(show_spinner="Initializing face detector...")
def get_cached_face_extractor(backend: str, margin_ratio: float) -> FaceExtractor:
    return FaceExtractor(backend=backend, margin_ratio=margin_ratio)


def build_analyzer(
    model_keys: list[str],
    backend: str,
    margin_ratio: float,
    threshold: float,
) -> DeepfakeAnalyzer:
    detectors = {key: get_cached_detector(key) for key in model_keys}
    extractor = get_cached_face_extractor(backend, margin_ratio)
    return DeepfakeAnalyzer(
        model_keys=model_keys,
        face_extractor=extractor,
        detectors=detectors,
        threshold=threshold,
    )


def _list_sample_files(extensions: set[str]) -> list[Path]:
    if not SAMPLES_DIR.is_dir():
        return []
    return sorted(
        p for p in SAMPLES_DIR.iterdir() if p.is_file() and p.suffix.lower() in extensions
    )


def _render_disagreement_callout(model_summaries: dict[str, float]) -> None:
    if len(model_summaries) < 2:
        return
    scores = list(model_summaries.values())
    spread = max(scores) - min(scores)
    if spread >= 0.30:
        st.warning(
            f"Model disagreement: selected classifiers differ by {spread * 100:.1f} percentage "
            "points. Check per-model scores and crops before relying on the combined score."
        )


def render_verdict_banner(verdict: str, fake_prob: float) -> None:
    confidence_pct = fake_prob * 100.0
    if verdict == "Fake":
        st.error(f"Verdict: Likely Manipulated / AI-Generated ({confidence_pct:.1f}% fake score)")
    elif verdict == "Real":
        st.success(f"Verdict: Likely Authentic ({(1.0 - fake_prob) * 100.0:.1f}% real confidence)")
    else:
        st.warning("No face detected in the uploaded media.")


def _serialize_image_report(result: ImageAnalysisResult, source_name: str) -> dict:
    faces_payload = []
    for face in result.faces:
        entry: dict = {
            "face_index": face.face_index,
            "backend": face.backend,
            "box": {
                "x1": face.box.x1,
                "y1": face.box.y1,
                "x2": face.box.x2,
                "y2": face.box.y2,
                "confidence": face.box.confidence,
            },
            "verdict": face.verdict,
            "fake_probability": face.fake_probability,
            "real_probability": face.real_probability,
            "models": {
                key: {
                    "label": pred.label,
                    "fake_probability": pred.fake_probability,
                    "real_probability": pred.real_probability,
                    "raw_scores": pred.raw_scores,
                }
                for key, pred in face.predictions.items()
            },
        }
        if face.forensics is not None:
            entry["forensics"] = {
                "high_freq_ratio": face.forensics.high_freq_ratio,
                "center_sharpness": face.forensics.center_sharpness,
                "border_sharpness": face.forensics.border_sharpness,
                "boundary_sharpness_ratio": face.forensics.boundary_sharpness_ratio,
                "noise_residual_std": face.forensics.noise_residual_std,
                "crop_resolution": list(face.forensics.crop_resolution),
                "interpretation_hint": face.forensics.interpretation_hint,
            }
        faces_payload.append(entry)

    return {
        "media_type": "image",
        "source": source_name,
        "verdict": result.verdict,
        "fake_probability": result.fake_probability,
        "real_probability": result.real_probability,
        "used_full_frame_fallback": result.used_full_frame_fallback,
        "model_summaries": result.model_summaries,
        "faces": faces_payload,
    }


def render_image_results(
    result: ImageAnalysisResult,
    original: Image.Image,
    source_name: str = "uploaded_image",
) -> None:
    render_verdict_banner(result.verdict, result.fake_probability)

    if result.used_full_frame_fallback:
        st.info(
            "No face bounding box was detected, so the full frame was scored as a fallback. "
            "Results are more reliable on clear frontal or near-frontal faces."
        )

    _render_disagreement_callout(result.model_summaries)

    if result.used_full_frame_fallback or not result.faces:
        st.subheader("Original Image")
        st.image(original, width="stretch")
    else:
        col_orig, col_ann = st.columns(2)
        with col_orig:
            st.subheader("Original Image")
            st.image(original, width="stretch")
        with col_ann:
            st.subheader("Detected Faces")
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
                    "Fake": f"{score * 100:.1f}%",
                    "Real": f"{(1.0 - score) * 100:.1f}%",
                }
            )
        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    section_title = (
        "Full-Frame Fallback Analysis"
        if result.used_full_frame_fallback
        else f"Detected Face Crops ({len(result.faces)})"
    )
    st.subheader(section_title)
    for face in result.faces:
        expander_label = (
            f"Full Frame: {face.verdict} ({face.fake_probability * 100:.1f}% fake) [{face.backend}]"
            if result.used_full_frame_fallback
            else (
                f"Face {face.face_index + 1}: {face.verdict} ({face.fake_probability * 100:.1f}% fake) "
                f"[{face.backend}]"
            )
        )
        with st.expander(expander_label, expanded=(face.face_index == 0)):
            left, right = st.columns(2)
            with left:
                crop_caption = "Full frame input" if result.used_full_frame_fallback else "Padded face crop"
                st.image(face.crop, caption=crop_caption, width="stretch")
            with right:
                if face.forensics is not None:
                    crop_w, crop_h = face.forensics.crop_resolution
                    st.image(
                        face.forensics.spectrum_image,
                        caption=f"2D FFT spectrum ({crop_w}x{crop_h} crop)",
                        width="stretch",
                    )

            rows = [
                {
                    "Model": pred.model_name,
                    "Verdict": pred.label,
                    "Fake (%)": round(pred.fake_probability * 100, 1),
                    "Real (%)": round(pred.real_probability * 100, 1),
                    "Raw": ", ".join(f"{k}: {v:.2f}" for k, v in pred.raw_scores.items()),
                }
                for pred in face.predictions.values()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

            if face.forensics is not None:
                st.caption(
                    f"High-freq energy ratio: `{face.forensics.high_freq_ratio:.3f}` | "
                    f"Center/border sharpness: `{face.forensics.boundary_sharpness_ratio:.2f}` | "
                    f"Noise residual std: `{face.forensics.noise_residual_std:.2f}`"
                )
                if face.forensics.interpretation_hint:
                    st.caption(face.forensics.interpretation_hint)
                st.caption(
                    "Reference ranges: high-freq ratio ~0.05-0.30 (lower when smoothed/compressed); "
                    "boundary ratio ~0.5-2.0 for uniform focus; noise std ~2-15 on uncompressed faces."
                )

    export_payload = _serialize_image_report(result, source_name=source_name)
    st.download_button(
        "Download JSON Report",
        data=json.dumps(export_payload, indent=2),
        file_name="image_deepfake_report.json",
        mime="application/json",
        key="download_image_json",
    )


def render_video_results(result: VideoAnalysisResult) -> None:
    render_verdict_banner(result.verdict, result.fake_probability)

    fallback_frames = sum(1 for fr in result.frame_results if fr.used_full_frame_fallback)
    if fallback_frames > 0:
        st.warning(
            f"Full-frame fallback was used on {fallback_frames} of {result.analyzed_frame_count} "
            "scored frames because no face bounding box was detected."
        )
    if result.duration_truncated:
        st.warning(
            f"Clip duration ({result.metadata.duration_seconds:.1f}s) exceeded the 60s limit. "
            "Only the first 60s were sampled."
        )

    _render_disagreement_callout(result.model_summaries)

    m1, m2, m3 = st.columns(3)
    m1.metric("Aggregated Fake", f"{result.fake_probability * 100:.1f}%")
    m2.metric("Face Frames", f"{result.faces_detected_frame_count} / {result.sampled_frame_count}")
    m3.metric("Clip Duration", f"{result.metadata.duration_seconds:.1f}s")
    st.caption(f"Temporal aggregation mode: `{result.aggregation_mode}`")

    t1, t2, t3 = st.columns(3)
    t1.metric("Frame Score Std", f"{result.score_std:.3f}")
    t2.metric("Max Frame Delta", f"{result.max_frame_delta:.3f}")
    t3.metric("Box Jitter", f"{result.box_jitter:.4f}")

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

    multi_model = len(result.model_summaries) > 1
    chart_rows = []
    for fr in result.frame_results:
        if fr.fake_probability is None:
            continue
        row: dict[str, float] = {"Timestamp (s)": fr.timestamp_seconds}
        if multi_model and len(fr.predictions) > 1:
            row["Ensemble"] = round(fr.fake_probability * 100, 1)
        for model_key, pred in fr.predictions.items():
            row[model_key] = round(pred.fake_probability * 100, 1)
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
                        f"t={fr.timestamp_seconds:.2f}s (frame {fr.frame_index}): "
                        f"{(fr.fake_probability or 0.0) * 100:.1f}% fake"
                    ),
                    width="stretch",
                )

    table_rows = [
        {
            "Frame": fr.frame_index,
            "Timestamp (s)": fr.timestamp_seconds,
            "Backend": fr.backend,
            "Full-Frame Fallback": fr.used_full_frame_fallback,
            "Verdict": fr.verdict,
            "Fake (%)": round(fr.fake_probability * 100, 1) if fr.fake_probability is not None else None,
        }
        for fr in result.frame_results
    ]
    with st.expander("All Sampled Frames"):
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    export_payload = {
        "media_type": "video",
        "verdict": result.verdict,
        "fake_probability": result.fake_probability,
        "real_probability": result.real_probability,
        "aggregation_mode": result.aggregation_mode,
        "sampled_frame_count": result.sampled_frame_count,
        "analyzed_frame_count": result.analyzed_frame_count,
        "faces_detected_frame_count": result.faces_detected_frame_count,
        "duration_truncated": result.duration_truncated,
        "temporal_consistency": {
            "score_std": result.score_std,
            "max_frame_delta": result.max_frame_delta,
            "box_jitter": result.box_jitter,
        },
        "metadata": result.metadata.__dict__,
        "model_summaries": result.model_summaries,
        "frames": table_rows,
    }
    st.download_button(
        "Download JSON Report",
        data=json.dumps(export_payload, indent=2),
        file_name="video_deepfake_report.json",
        mime="application/json",
        key="download_video_json",
    )


def main() -> None:
    _inject_styles()
    st.markdown(
        """
        <div class="app-header">
            <h1>Deepfake Detection: Image and Video Analyzer</h1>
            <p>Face extraction, dual-backbone classification (CommunityForensics ViT vs. SigLIP2), temporal video aggregation, and frequency diagnostics.</p>
        </div>
        """,
        unsafe_allow_html=True,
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
            help="'auto' tries MediaPipe first and falls back to OpenCV Haar cascades.",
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
        sample_images = _list_sample_files(IMAGE_EXTENSIONS)
        sample_img_choice = "None"
        if sample_images:
            sample_img_choice = st.selectbox(
                "Sample Media",
                options=["None"] + [p.name for p in sample_images],
                disabled=(uploaded_image is not None),
                help="Clear the uploaded image above to test bundled samples.",
                key="sample_image_select",
            )

        image_bytes: bytes | None = None
        image_source_name = ""
        if uploaded_image is not None:
            image_bytes = uploaded_image.getvalue()
            image_source_name = uploaded_image.name
        elif sample_img_choice != "None":
            sample_path = SAMPLES_DIR / sample_img_choice
            if sample_path.is_file():
                image_bytes = sample_path.read_bytes()
                image_source_name = sample_img_choice

        if image_bytes is not None:
            digest = hashlib.sha256(image_bytes).hexdigest()
            request_key = (
                digest,
                tuple(selected_models),
                face_backend,
                margin_ratio,
                threshold,
                fallback_full,
            )
            cached_img = st.session_state.get("image_analysis_cache")
            if cached_img is None or cached_img.get("key") != request_key:
                try:
                    image = open_rgb_image(io.BytesIO(image_bytes))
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
                    st.session_state["image_analysis_cache"] = {
                        "key": request_key,
                        "image": image,
                        "result": result,
                        "source_name": image_source_name,
                    }
                except Exception as exc:
                    st.session_state.pop("image_analysis_cache", None)
                    st.error(f"Could not analyze the selected image: {exc}")

            active_img = st.session_state.get("image_analysis_cache")
            if active_img is not None:
                render_image_results(
                    active_img["result"],
                    active_img["image"],
                    source_name=active_img["source_name"],
                )
        else:
            st.session_state.pop("image_analysis_cache", None)

    with tab_vid:
        uploaded_video = st.file_uploader(
            "Upload a short video clip (MP4, MOV, AVI, WebM)",
            type=["mp4", "mov", "avi", "webm"],
        )
        sample_videos = _list_sample_files(VIDEO_EXTENSIONS)
        sample_vid_choice = "None"
        if sample_videos:
            sample_vid_choice = st.selectbox(
                "Sample Media",
                options=["None"] + [p.name for p in sample_videos],
                disabled=(uploaded_video is not None),
                help="Clear the uploaded video above to test bundled samples.",
                key="sample_video_select",
            )

        video_bytes: bytes | None = None
        sample_vid_path: Path | None = None
        video_source_id: str | None = None
        video_suffix = ".mp4"
        if uploaded_video is not None:
            video_bytes = uploaded_video.getvalue()
            video_suffix = Path(uploaded_video.name).suffix or ".mp4"
            video_source_id = hashlib.sha256(video_bytes).hexdigest()
        elif sample_vid_choice != "None":
            candidate = SAMPLES_DIR / sample_vid_choice
            if candidate.is_file():
                sample_vid_path = candidate
                video_source_id = f"sample:{candidate}"

        if video_source_id is not None:
            st.video(video_bytes if video_bytes is not None else str(sample_vid_path))
            video_settings_key = (
                tuple(selected_models),
                face_backend,
                margin_ratio,
                threshold,
                fallback_full,
                num_frames,
                agg_mode,
            )
            cached_vid = st.session_state.get("video_analysis_cache")
            if cached_vid is not None and cached_vid.get("source_id") != video_source_id:
                st.session_state.pop("video_analysis_cache", None)
                cached_vid = None

            if st.button("Analyze Video", type="primary", key="analyze_video_btn"):
                tmp_path: Path | None = None
                try:
                    if video_bytes is not None:
                        with tempfile.NamedTemporaryFile(delete=False, suffix=video_suffix) as tmp:
                            tmp.write(video_bytes)
                            tmp_path = Path(tmp.name)
                        target_path = tmp_path
                    else:
                        assert sample_vid_path is not None
                        target_path = sample_vid_path

                    with st.spinner("Sampling video frames and scoring detected faces..."):
                        analyzer = build_analyzer(
                            selected_models,
                            backend=face_backend,
                            margin_ratio=margin_ratio,
                            threshold=threshold,
                        )
                        vid_result = analyzer.analyze_video(
                            target_path,
                            num_frames=num_frames,
                            aggregation_mode=agg_mode,
                            fallback_to_full_frame=fallback_full,
                        )
                    st.session_state["video_analysis_cache"] = {
                        "source_id": video_source_id,
                        "settings_key": video_settings_key,
                        "result": vid_result,
                    }
                except Exception as exc:
                    st.session_state.pop("video_analysis_cache", None)
                    st.error(f"Video analysis failed: {exc}")
                finally:
                    if tmp_path is not None:
                        tmp_path.unlink(missing_ok=True)

            active_vid = st.session_state.get("video_analysis_cache")
            if active_vid is not None:
                if active_vid.get("settings_key") != video_settings_key:
                    st.info("Sidebar settings changed since this clip was analyzed. Click Analyze Video to recompute.")
                render_video_results(active_vid["result"])
        else:
            st.session_state.pop("video_analysis_cache", None)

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
            - 2D FFT spectrum and Laplacian boundary sharpness metrics are rough signal-level cues; heavy JPEG compression triggers similar shifts.
            """
        )


if __name__ == "__main__":
    main()
