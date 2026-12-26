import streamlit as st
import cv2
import numpy as np
from PIL import Image #python imaging library. this library allows python to read,open,edit etc. an image.
from transformers import pipeline # transformer is a lib. of hugging face,pipeline it helps us to load model. 
st.title("DeepFake Photo & Video Detector")
st.write("WELCOME!!")
@st.cache_resource ##this line stores data so that baar baar apn ko load na karna pade.
def load_model():
    return pipeline("image-classification", model="dima806/deepfake_vs_real_image_detection")
classifier = load_model()
detector = cv2.FaceDetectorYN.create("face_detection_yunet_2023mar.onnx", "", (320, 320), 0.7, 0.3, 5000)

st.header("Upload Image")
uploaded_file = st.file_uploader("choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.success("Image Uploaded Successfully")
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image")
    img = np.array(image)

    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    detector.setInputSize((img.shape[1], img.shape[0]))
    _, faces = detector.detect(bgr)

    if faces is None or len(faces)==0:
        st.error("No face detected")
    else:
        x, y, w, h = [int(v) for v in max(faces, key=lambda f: f[2] * f[3])[:4]]
        mx, my = int(w * 0.6), int(h * 0.6)
        H, W = img.shape[:2]
        crop = img[max(0, y - my):min(y + h + my, H),
                   max(0, x - mx):min(x + w + mx, W)]
        st.image(crop, caption="Cropped Face")

        result = classifier(Image.fromarray(crop))
        for r in result:
            st.write(f"{r['label']}: {r['score'] * 100:.2f}%")