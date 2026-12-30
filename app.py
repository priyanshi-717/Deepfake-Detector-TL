"""Streamlit Web App — Image Deepfake Detection MVP.

Run with:
    streamlit run app.py
"""

from pathlib import Path

from PIL import Image, UnidentifiedImageError
import streamlit as st

from src.detector import DEFAULT_MODEL_ID, DeepfakeDetector
from src.pipeline import DeepfakeImagePipeline

SUPPORTED_EXTENSIONS = ["jpg", "jpeg", "png", "webp"]
SAMPLE_IMAGE_PATH = Path("data/sample.jpg")


st.set_page_config(
    page_title="Deepfake Image Detector",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading pre-trained ViT deepfake detector...")
def load_detector(model_id: str) -> DeepfakeDetector:
    return DeepfakeDetector(model_id=model_id)


def render_score_bars(real_score: float, fake_score: float) -> None:
    col_r, col_f = st.columns(2)
    with col_r:
        st.metric("Real", f"{real_score:.1%}")
        st.progress(min(max(real_score, 0.0), 1.0))
    with col_f:
        st.metric("AI-Manipulated", f"{fake_score:.1%}")
        st.progress(min(max(fake_score, 0.0), 1.0))


def main() -> None:
    st.title("🔍 Deepfake Image Detector (MVP)")
    st.caption(
        "Pipeline: **Input Image → Face Detection → Face Cropping → Preprocessing → "
        "ViT Classification → Confidence Scores**"
    )

    with st.sidebar:
        st.header("Settings")
        face_backend_label = st.selectbox(
            "Face Detector Backend",
            options=["MediaPipe (Recommended)", "Haar Cascade (OpenCV)"],
            index=0,
        )
        face_backend = "mediapipe" if "MediaPipe" in face_backend_label else "haar"

        min_confidence = st.slider(
            "Min Face Detection Confidence",
            min_value=0.2,
            max_value=0.95,
            value=0.5,
            step=0.05,
            help="Used by the MediaPipe face detector.",
        )
        padding_ratio = st.slider(
            "Face Crop Padding Ratio",
            min_value=0.0,
            max_value=0.5,
            value=0.2,
            step=0.05,
            help="Adds context around each detected face before classification.",
        )
        fallback_full_frame = st.checkbox(
            "Enable full-frame fallback when no face is detected",
            value=False,
            help="Useful for non-face AI-generated images.",
        )

        st.divider()
        st.subheader("Model Information")
        st.markdown(
            f"**Model ID:** `{DEFAULT_MODEL_ID}`  \n"
            "**Architecture:** Vision Transformer (`google/vit-base-patch16-224-in21k`)  \n"
            "**Input Size:** `224 × 224` RGB  \n"
            "**Classes:** `Real` vs `AI-Manipulated` (`Realism` / `Deepfake`)"
        )
        st.warning(
            "Prototype disclaimer: predictions reflect probabilities on the pre-trained "
            "model's distribution. Do not treat single-image scores as conclusive proof."
        )

    uploaded_file = st.file_uploader(
        "Upload an image to analyze (JPG, JPEG, PNG, WEBP)",
        type=SUPPORTED_EXTENSIONS,
    )

    use_sample = False
    if uploaded_file is None and SAMPLE_IMAGE_PATH.exists():
        use_sample = st.checkbox("Preview with bundled sample image (`data/sample.jpg`)")

    pil_image = None
    source_name = ""

    if uploaded_file is not None:
        source_name = uploaded_file.name
        try:
            pil_image = Image.open(uploaded_file)
            pil_image.load()
            pil_image = pil_image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(
                f"Invalid or corrupted image file (`{source_name}`). "
                f"Please upload a valid JPG, JPEG, PNG, or WEBP image. Details: {exc}"
            )
            return
    elif use_sample:
        source_name = SAMPLE_IMAGE_PATH.name
        pil_image = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    else:
        st.info("Upload an image above to run face extraction and deepfake detection.")
        return

    # Load model (cached across reruns)
    try:
        detector = load_detector(DEFAULT_MODEL_ID)
    except Exception as exc:
        st.error(f"Failed to load pre-trained model `{DEFAULT_MODEL_ID}`: {exc}")
        return

    pipeline = DeepfakeImagePipeline(
        model_id=DEFAULT_MODEL_ID,
        face_backend=face_backend,
        min_detection_confidence=min_confidence,
        detector=detector,
    )

    with st.spinner("Detecting faces and running inference..."):
        result = pipeline.analyze_pil(
            pil_image,
            padding_ratio=padding_ratio,
            fallback_to_full_frame=fallback_full_frame,
            min_detection_confidence=min_confidence,
        )

    # Top side-by-side view
    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.subheader("Uploaded Image")
        st.image(result.input_image_rgb, caption=f"{source_name} ({pil_image.width}×{pil_image.height}px)", width="stretch")
    with col_ann:
        st.subheader("Detection Result")
        st.image(
            result.annotated_image_rgb,
            caption=f"Backend: {result.detector_backend}",
            width="stretch",
        )

    # Status banner & overall prediction
    st.divider()
    if not result.faces:
        st.warning(result.message)
        return

    if not result.face_detected and result.used_full_frame_fallback:
        st.info(result.message)
    else:
        st.success(result.message)

    st.subheader("Overall Prediction")
    if result.overall_label == "Real":
        st.success(f"Prediction: **Real** (confidence: {result.overall_real_score:.1%})")
    else:
        st.error(f"Prediction: **AI-Manipulated** (confidence: {result.overall_fake_score:.1%})")
    render_score_bars(result.overall_real_score or 0.0, result.overall_fake_score or 0.0)

    # Per-face breakdown (supports multi-face images cleanly)
    st.divider()
    st.subheader(
        "Full-Frame Fallback Analysis"
        if result.used_full_frame_fallback
        else f"Extracted Face Analysis ({len(result.faces)} detected)"
    )

    for face in result.faces:
        pred = face.prediction
        with st.container(border=True):
            c_img, c_info = st.columns([1, 2])
            with c_img:
                caption = (
                    "Full Frame"
                    if face.is_full_frame
                    else f"Face #{face.index} ({face.crop_rgb.shape[1]}×{face.crop_rgb.shape[0]}px)"
                )
                st.image(face.crop_rgb, caption=caption, width="stretch")
            with c_info:
                badge = "🟢 Real" if pred.label == "Real" else "🔴 AI-Manipulated"
                title = "Full-Frame Result" if face.is_full_frame else f"Face #{face.index}"
                st.markdown(f"### {title}: {badge}")
                render_score_bars(pred.real_score, pred.fake_score)

                with st.expander("Technical Details (logits, raw labels, bbox)"):
                    st.write(
                        {
                            "raw_label": pred.raw_label,
                            "bbox_xyxy": list(face.bbox),
                            "detection_confidence": round(face.detection_confidence, 4),
                            "probabilities": {k: round(v, 5) for k, v in pred.probabilities.items()},
                            "logits": {k: round(v, 4) for k, v in pred.logits.items()},
                            "model_id": pred.model_id,
                            "device": str(detector.device),
                        }
                    )


if __name__ == "__main__":
    main()
