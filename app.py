"""Streamlit demo for the frozen EfficientNetB0 4:3 checkpoint."""
from pathlib import Path
import streamlit as st
import pandas as pd

st.set_page_config(page_title="FaceCheck | Deepfake detector", page_icon="🔍", layout="wide")

st.title("FaceCheck")
st.caption("Image & video deepfake detection · Fine-tuned EfficientNetB0")
st.warning("Experimental classifier: can miss manipulated media and flag genuine media. Model scores are not calibrated probabilities or proof of authenticity.")

with st.sidebar:
    st.header("Detector settings")
    media_type = st.radio("Media type", ["Image", "Video"])
    n_frames = st.slider("Frames to sample", 1, 20, 5) if media_type == "Video" else 5
    st.markdown("**Decision threshold:** 0.50")
    st.caption("Full-range MediaPipe → face crop → RGB 224×224 padded resize → frozen 4:3 model.")
    st.divider()
    st.markdown("**Evaluation scope**")
    st.caption("Selected manipulation types: 95% accuracy (40 videos). Broad subset: 66.7% (24 videos). External image set: 49% after cropping (100 images). Training overlap unverified; selected categories were chosen after seeing earlier results.")

@st.cache_resource
def resources():
    from inference import load_resources
    return load_resources()

def score_panel(decision):
    if decision is None:
        st.info("No faces could be classified. No Real/Fake verdict is available.")
        return
    left, right = st.columns(2)
    left.metric("Model prediction", decision["label"])
    right.metric("Fake score", f'{decision["fake_score"]:.1%}')
    st.progress(decision["fake_score"], text="Fake score (Real score = complement)")
    st.caption(f'Real score: {decision["real_score"]:.1%}. This is a model score, not a reliability estimate.')

def faces_panel(items, video=False):
    if not items:
        return
    st.subheader("Detected face crops (model inputs)")
    for start in range(0, min(len(items), 12), 4):
        cols = st.columns(4)
        for col, face in zip(cols, items[start:start+4]):
            p = face["fake_score"]
            frame = f'Frame {face["frame"]} · ' if video else ""
            col.image(face["preview"], caption=f'{frame}Fake score {p:.1%}', use_container_width=True)

checkpoint = Path(__file__).resolve().parent / "stage2_best_model.keras"
if not checkpoint.is_file():
    st.error("Model checkpoint missing. Add your finalized stage2_best_model.keras to the project root before running detection.")

types = ["jpg", "jpeg", "png", "webp"] if media_type == "Image" else ["mp4", "mov", "avi", "mkv", "webm"]
upload = st.file_uploader(f"Upload an {media_type.lower()}" if media_type=="Image" else "Upload a short video",
                          type=types, key=f"upload_{media_type}",
                          help="Maximum 50 MB. Videos: maximum 2 minutes. Use media you are permitted to process.")
if upload is not None:
    if upload.size > 50 * 1024 * 1024:
        st.error("File exceeds the 50 MB limit.")
        st.stop()
    if media_type == "Image":
        st.image(upload, caption="Uploaded image", width=360)
    else:
        st.video(upload)
    st.caption("Uploads are processed in this session; video temporary files are deleted after analysis. Do not upload sensitive media to a public service.")
    if st.button("Analyze media", type="primary", disabled=not checkpoint.is_file()):
        try:
            with st.spinner("Loading detector and model…"):
                model, detector = resources()
            from inference import read_image, classify_frame, summarize, scan_video
            if media_type == "Image":
                with st.spinner("Detecting and classifying faces…"):
                    upload.seek(0)
                    frame = read_image(upload)
                    faces = classify_frame(frame, model, detector)
                st.subheader("Analysis result")
                score_panel(summarize([item["fake_score"] for item in faces]))
                st.caption(f"Faces scored: {len(faces)}")
                faces_panel(faces)
                if len(faces) > 1:
                    st.caption("Image score is the mean of detected face scores; averaging may hide an individual manipulated face.")
                    st.dataframe(pd.DataFrame([{"Face": i+1, "Fake score": f["fake_score"]} for i,f in enumerate(faces)]),
                                 hide_index=True, use_container_width=True)
            else:
                progress = st.progress(0, text="Sampling video…")
                result = scan_video(upload, Path(upload.name).suffix.lower(), n_frames, model, detector,
                                    lambda i,n: progress.progress(i/n, text=f"Processed {i}/{n} sampled frames"))
                progress.empty()
                st.subheader("Video analysis result")
                score_panel(result["decision"])
                st.caption(f'{result["decoded"]}/{result["requested"]} sampled frames decoded · {result["faces"]} faces scored · {result["duration"]:.1f}s')
                if result["decoded"] < result["requested"] or any(r["Faces"] == 0 for r in result["rows"]):
                    st.warning("Some sampled frames could not be scored. Only detected faces contribute to the result.")
                st.caption("Video score is the mean of all detected face scores across sampled frames, not a temporal neural network.")
                table = pd.DataFrame(result["rows"])
                st.dataframe(table, hide_index=True, use_container_width=True)
                scored = table.dropna(subset=["Fake score"])
                if not scored.empty:
                    st.line_chart(scored.set_index("Time (s)")[["Fake score"]], y_label="Mean fake score")
                faces_panel(result["previews"], video=True)
                st.download_button("Download frame scores (CSV)", table.to_csv(index=False).encode("utf-8"),
                                   "frame_scores.csv", "text/csv", on_click="ignore")
        except Exception as error:
            st.error(f"Analysis could not be completed: {error}")
