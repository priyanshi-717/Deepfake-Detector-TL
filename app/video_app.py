import sys
import os
file = __file__
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(file)), "..", "src"))
import streamlit as st
import numpy as np
import tempfile
from video_classifier import score_video
from video_to_face_detection import load_detector
from image_classifier import classify

@st.cache_resource
def get_detector():
    return load_detector()    #creating the detector once and store in cache memory of app so that we do not have to create it everytime the app reruns itself

detector = get_detector()

st.title("Deepfake Classifier")
st.header("Upload the Video Below")
frame_interval = st.slider(
    "Frame sampling interval (seconds)",
    min_value=0.1,
    max_value=5.0,
    value=1.0,
    step=0.1,
    help="Lower this value for very short videos so more frames are sampled.",
)
uploaded_file = st.file_uploader("Upload the short video in this window",type=["mp4","mov","avi"])        #take file from app interface
if uploaded_file is not None:
    suffix = os.path.splitext(uploaded_file.name)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    with st.spinner("Processing video....",show_time=True):
        try:
            scores, n_sampled = score_video(tmp_path, detector, lambda face: classify(face)["fake"],frame_interval=frame_interval)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
    
    if not scores:
        st.warning("No face detected in videos.")       #handling no face case
    else:
        st.write({"frames_sampled": n_sampled, "frames_used": len(scores),"video_fake_score": np.mean(scores)})
        st.subheader("Final prediction:")
        if np.mean(scores)>0.5 :
            st.subheader("Deepfake")
        else :
            st.subheader("Real")

    st.subheader("Uploaded video:")
    st.video(uploaded_file)            #showing uploaded video at the end
else:
    st.info("Please upload a short .mp4, .mov, or .avi video to run the classifier.")
