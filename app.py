"""Week 2 Streamlit MVP: Image Deepfake Detector web interface."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from src.classifier import (
    AVAILABLE_MODELS,
    DeepfakeClassifier,
    FacePrediction,
)
from src.face_detector import bgr_to_rgb
from src.frame_sampler import load_image
from src.pipeline import extract_faces_from_media


@st.cache_resource(show_spinner="Loading pre-trained deepfake classifier...")
def load_classifier(model_name: str) -> DeepfakeClassifier:
    """Load and cache the HuggingFace deepfake classifier across Streamlit reruns."""
    return DeepfakeClassifier(model_name=model_name)


def annotate_image(rgb_image: np.ndarray, predictions: list[FacePrediction]) -> np.ndarray:
    """Draw color-coded bounding boxes and confidence labels on a copy of an RGB image."""
    annotated = rgb_image.copy()
    line_thickness = max(2, int(round(max(annotated.shape[:2]) / 300)))
    font_scale = max(0.5, max(annotated.shape[:2]) / 1100)

    for idx, item in enumerate(predictions, start=1):
        box = item.face.box
        pred = item.prediction
        color = (220, 53, 69) if pred.label == "Fake" else (25, 135, 84)
        x1, y1 = box.x, box.y
        x2, y2 = box.x + box.width, box.y + box.height

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)
        label_text = f"#{idx} {pred.label} ({pred.confidence * 100:.1f}%)"
        (text_w, text_h), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, line_thickness - 1)
        )
        label_top = max(0, y1 - text_h - baseline - 6)
        cv2.rectangle(
            annotated,
            (x1, label_top),
            (x1 + text_w + 8, label_top + text_h + baseline + 6),
            color,
            -1,
        )
        cv2.putText(
            annotated,
            label_text,
            (x1 + 4, label_top + text_h + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, line_thickness - 1),
            cv2.LINE_AA,
        )

    return annotated


def main() -> None:
    st.set_page_config(
        page_title="Deepfake Detector",
        page_icon="🕵️",
        layout="wide",
    )

    st.title("Deepfake Detector")
    st.caption(
        "Upload a portrait or group image to extract faces with MediaPipe and classify "
        "each face as **Real** or **AI-Manipulated (Fake)** using a pre-trained Vision Transformer."
    )

    with st.sidebar:
        st.header("Settings")
        selected_label = st.selectbox(
            "Pre-trained model",
            options=list(AVAILABLE_MODELS.keys()),
            index=0,
        )
        model_name = AVAILABLE_MODELS[selected_label]

        padding_ratio = st.slider(
            "Face crop padding",
            min_value=0.10,
            max_value=0.30,
            value=0.20,
            step=0.05,
            help="Extra margin around each detected face to preserve jawline and hairline artifacts.",
        )
        min_confidence = st.slider(
            "Min face detection confidence",
            min_value=0.30,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        fake_threshold = st.slider(
            "Fake classification threshold",
            min_value=0.30,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Faces with Fake probability at or above this threshold are flagged as Fake.",
        )

        st.divider()
        st.info(
            "Images are processed in a temporary file and deleted immediately after inference. "
            "Predictions are probabilistic and not forensic proof."
        )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )

    if uploaded_file is None:
        st.info("Upload an image above to run deepfake detection.")
        return

    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            tmp_path = Path(tmp_file.name)

        original_rgb = bgr_to_rgb(load_image(tmp_path).bgr_frame)

        with st.spinner("Detecting faces..."):
            extraction = extract_faces_from_media(
                media_path=tmp_path,
                padding_ratio=padding_ratio,
                min_detection_confidence=min_confidence,
            )

        if not extraction.faces:
            st.warning(
                "No faces were detected in this image. Try a clearer frontal face photo "
                "or lower the **Min face detection confidence** slider in the sidebar."
            )
            st.image(original_rgb, caption=uploaded_file.name, width="stretch")
            return

        classifier = load_classifier(model_name)
        with st.spinner("Classifying detected faces..."):
            predictions = classifier.classify_detected_faces(
                extraction.faces,
                fake_threshold=fake_threshold,
            )
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    fake_count = sum(1 for item in predictions if item.prediction.label == "Fake")
    max_fake_prob = max(item.prediction.fake_prob for item in predictions)
    overall_label = "Fake" if fake_count > 0 else "Real"
    overall_conf = max_fake_prob if overall_label == "Fake" else (1.0 - max_fake_prob)

    if overall_label == "Fake":
        st.error(
            f"**Overall Verdict: AI-Manipulated / Fake** — "
            f"{fake_count} of {len(predictions)} face(s) flagged "
            f"(peak Fake probability: **{max_fake_prob * 100:.1f}%**)"
        )
    else:
        st.success(
            f"**Overall Verdict: Likely Real** — "
            f"0 of {len(predictions)} face(s) flagged "
            f"(Real confidence: **{overall_conf * 100:.1f}%**)"
        )

    col_img, col_metrics = st.columns([3, 2])
    with col_img:
        annotated = annotate_image(original_rgb, predictions)
        st.image(annotated, caption="Annotated Detection Results", width="stretch")

    with col_metrics:
        st.subheader("Summary")
        m1, m2 = st.columns(2)
        m1.metric("Faces Detected", len(predictions))
        m2.metric("Faces Flagged Fake", fake_count)
        m3, m4 = st.columns(2)
        m3.metric("Peak Fake Score", f"{max_fake_prob * 100:.1f}%")
        m4.metric("Model", selected_label.split(" (")[0])

    st.subheader("Per-Face Analysis")
    cols_per_row = min(4, len(predictions))
    for row_start in range(0, len(predictions), cols_per_row):
        row_items = predictions[row_start : row_start + cols_per_row]
        cols = st.columns(cols_per_row)
        for offset, (col, item) in enumerate(zip(cols, row_items)):
            face_num = row_start + offset + 1
            pred = item.prediction
            with col:
                st.image(
                    item.face.resized_rgb,
                    caption=f"Face #{face_num} (det conf={item.face.box.confidence:.2f})",
                    width="stretch",
                )
                badge = "🔴 **Fake**" if pred.label == "Fake" else "🟢 **Real**"
                st.markdown(f"{badge} — **{pred.confidence * 100:.1f}%**")
                st.progress(pred.fake_prob, text=f"Fake: {pred.fake_prob * 100:.1f}% | Real: {pred.real_prob * 100:.1f}%")


if __name__ == "__main__":
    main()
