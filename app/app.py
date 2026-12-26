import sys
import os
file = __file__
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(file)), "..", "src"))
import streamlit as st
import cv2 as cv
import numpy as np
from video_to_face_detection import load_detector
from image_classifier import process_image

@st.cache_resource
def get_detector():
    return load_detector()    #creating the detector once and store in cache memory of app so that we do not have to create it everytime the app reruns itself

detector = get_detector()

st.title("Deepfake Classifier")
st.header("Upload the Image Below")
uploaded_file = st.file_uploader("Upload the image in this window", type=["jpg", "jpeg", "png"])        #take file from app interface
if uploaded_file is not None:                   #handling reading error case
    file_bytes = np.frombuffer(uploaded_file.getvalue(), np.uint8)
    img = cv.imdecode(file_bytes, cv.IMREAD_COLOR)  #bgr image
    if img is None:
        st.error("Could not read this file as an image.")       #handling wrong file case
        st.stop()
    results = process_image(bgr=img,detector=detector)  #getting results
    if not results:
        st.warning("No face detected in this image.")       #handling no face case
    cnt=1
    st.subheader("Results for each face:")
    for result in results:
        cap = "face" + str(cnt)     #showing a score for each face in the image
        st.image(result['face'],caption=cap,channels="BGR")
        st.write(f"Scores: {result['scores']}")
        st.write(f"{"Verdict: "}{result['label']}")
        cnt=cnt+1
    st.subheader("Uploaded image:")
    st.image(img,channels="BGR")            #showing uploaded image at the end

