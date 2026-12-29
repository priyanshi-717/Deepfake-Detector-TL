import streamlit as st
from PIL import Image, ImageDraw
from detector import load_models, detect_and_crop_faces, predict_face

st.set_page_config(page_title="Deepfake Image Detector", page_icon="🕵️", layout="centered")
st.title("🕵️ Deepfake Image Detector (MVP)")
st.write("Upload an image to detect faces and check whether they appear **Real** or **AI-Manipulated**.")


@st.cache_resource
def get_pipeline():
    return load_models()


with st.spinner("Loading face detector and ViT deepfake classifier..."):
    face_detector, processor, classifier = get_pipeline()

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    crops, boxes = detect_and_crop_faces(image, face_detector)

    if not crops:
        st.warning("No human face detected in this image. Try a clearer front-facing photo.")
        st.image(image, caption="Uploaded Image", width="stretch")
    else:
        # Draw bounding boxes on a copy of the original image
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        results = []

        for idx, (crop, box) in enumerate(zip(crops, boxes)):
            label, conf, scores = predict_face(crop, processor, classifier)
            results.append((crop, label, conf, scores))

            is_fake = "fake" in label.lower()
            color = "red" if is_fake else "green"
            draw.rectangle(box, outline=color, width=4)
            draw.text((box[0], max(0, box[1] - 18)), f"Face {idx+1}: {label} ({conf:.1%})", fill=color)

        st.image(annotated, caption=f"Detected {len(crops)} face(s)", width="stretch")
        st.divider()

        for idx, (crop, label, conf, scores) in enumerate(results):
            col1, col2 = st.columns([1, 2])
            with col1:
                st.image(crop, caption=f"Face #{idx + 1}", width=160)
            with col2:
                is_fake = "fake" in label.lower()
                if is_fake:
                    st.error(f"**Prediction:** {label} ({conf:.2%} confidence)")
                else:
                    st.success(f"**Prediction:** {label} ({conf:.2%} confidence)")

                for cls_name, prob in scores.items():
                    st.write(f"- **{cls_name}:** {prob:.2%}")
                    st.progress(prob)