import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from faces import FaceCropper
from classifier import DeepfakeClassifier, RECOMMENDED_MARGIN

MODEL_A = "dima806/deepfake_vs_real_image_detection"
MODEL_B = "prithivMLmods/Deep-Fake-Detector-Model"

st.set_page_config(page_title="Deepfake Detector", page_icon="🕵️")
st.title("Deepfake Detector")
st.caption("Upload an image. The app finds each face and estimates how likely it is to be fake.")


@st.cache_resource
def load_classifier(model_name):
    return DeepfakeClassifier(model_name)


with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", [MODEL_A, MODEL_B])
    if model_name == MODEL_B:
        st.warning("In my tests this model did not separate real from fake faces "
                   "at any crop margin. Use Model A for meaningful results.")
    min_conf = st.slider("Face detection confidence", 0.3, 0.9, 0.5, 0.05)
    # key=... makes the slider reset to the recommended value when the model changes
    margin = st.slider("Crop margin", 0.0, 2.0,
                       RECOMMENDED_MARGIN.get(model_name, 1.0), 0.1,
                       key=f"margin_{model_name}")
    threshold = st.slider("Fake threshold", 0.1, 0.9, 0.5, 0.05)

clf = load_classifier(model_name)
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    image = Image.open(file).convert("RGB")
    st.image(image, caption="Uploaded image", use_container_width=True)

    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)   # PIL is RGB, OpenCV is BGR
    crops = FaceCropper(margin=margin, min_conf=min_conf).crop(frame)
    if not crops:
        st.warning("No face found, so the whole image is classified. This is less reliable.")
        crops = [frame]

    for i, crop in enumerate(crops, start=1):
        result = clf.predict(crop, threshold=threshold)
        left, right = st.columns([1, 2])
        left.image(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), caption=f"Face {i}")
        if result["label"] == "Fake":
            right.error(f"Model says FAKE ({result['fake_prob']:.1%} fake probability)")
        else:
            right.success(f"Model says REAL ({1 - result['fake_prob']:.1%} real probability)")
        right.progress(result["fake_prob"], text="Fake probability")

    st.caption("Detectors can be wrong, and results depend on how the face is cropped. "
               "In my tests, Model A gave wrong 'Fake' results on real faces when the "
               "crop margin was small, and worked much better with a wide margin.")