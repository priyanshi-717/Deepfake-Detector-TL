"""Weeks 2 and 3: image and short-video deepfake detector web app.

Run from the project root:
    streamlit run app.py
The colours and fonts are in .streamlit/config.toml.
"""
import base64
import sys
import tempfile
from pathlib import Path

import cv2
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))     # lets us import our own files from src/

VIDEO_TYPES = ["mp4", "mov", "avi", "webm", "mkv"]
COLOURS = {"Real": "#0B6E54", "Not sure": "#8A5A00", "AI-Manipulated": "#B3261E"}

STYLE = """<style>
.block-container {max-width: 1080px; padding-top: 3.5rem}
.verdict {font: 800 2.6rem/1.1 Archivo, sans-serif; letter-spacing: -.02em; margin: 0 0 .4rem}
.verdict.small {font-size: 1.35rem}
.scale {position: relative; display: flex; gap: 2px; margin: 1.9rem 0 .5rem}
.zone {font-size: .8rem; font-weight: 600; white-space: nowrap; overflow: hidden}
.zone i {display: block; height: 10px; margin-bottom: .3rem; background: currentColor}
.zone:last-of-type {text-align: right}
.needle {position: absolute; top: -1.6rem; transform: translateX(-50%); font-weight: 700; font-size: .9rem; text-align: center}
.needle::after {content: ""; display: block; width: 3px; height: 20px; margin: 0 auto; background: #14212B}
.strip {display: flex; gap: 3px; overflow-x: auto; background: #14212B; padding: 14px 10px; border-radius: 4px}
.frame {flex: 1 1 0; min-width: 52px; color: #fff; font-size: .8rem; text-align: center; font-variant-numeric: tabular-nums}
.frame img, .blank {width: 100%; aspect-ratio: 1; display: block}
.blank {background: #2C3E4B; display: grid; place-content: center}
.frame b {display: block; padding: 2px 0; background: #2C3E4B}
</style>"""

st.set_page_config(page_title="Deepfake Detector", page_icon=":material/frame_inspect:", layout="wide")
st.html(STYLE)
st.title("Deepfake Detector")
st.markdown("Upload a photo or a short video. Every face is checked for signs of AI editing.")
upload = st.file_uploader("Choose a photo or video", type=["jpg", "jpeg", "png", "webp", "bmp", *VIDEO_TYPES])

# PyTorch and Transformers take a while to import the first time, so we import them
# only after the page is drawn. Python remembers imports, so later clicks are instant.
with st.spinner("Starting up (only slow the first time)..."):
    from detector import CROP_MARGIN, MIN_FACE, analyse_image, load_classifier, load_video_classifier, read_image
    from face_pipeline import load_detector
    from video import FRAMES, analyse_video


@st.cache_resource(show_spinner="Loading the models (only the first time)...")
def load_models():
    """Load the models once. Streamlit reruns this file on every click, so we cache them."""
    classifier = load_classifier()
    return load_detector(), classifier, load_video_classifier(classifier)


def to_rgb(image_bgr):
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


# ---------- Small pieces of the page ----------

def verdict_html(label, small=False, extra=""):
    return f'<p class="verdict{" small" if small else ""}" style="color:{COLOURS[label]}">{label}{extra}</p>'


def scale_html(fake, not_sure):
    """A bar from 0 to 100% with the three answers, and a needle at this Fake score."""
    low, high = not_sure
    widths = {"Real": low, "Not sure": high - low, "AI-Manipulated": 1 - high}
    zones = "".join(f'<div class="zone" style="width:{width:.0%};color:{COLOURS[name]}"><i></i>{name}</div>'
                    for name, width in widths.items() if width > 0)
    place = min(max(fake, 0.04), 0.96)                     # keeps the number inside the page
    return f'<div class="scale">{zones}<div class="needle" style="left:{place:.1%}">{fake:.0%}</div></div>'


def strip_html(frames, not_sure):
    """Every checked frame in order, like a film strip, with its own Fake score."""
    cells = []
    for frame in frames:
        if frame["fake"] is None:
            picture, score, colour = '<div class="blank">No face</div>', "-", "#2C3E4B"
        else:
            # The crop is RGB and OpenCV saves BGR. to_rgb swaps the two either way.
            small = cv2.resize(to_rgb(frame["face"]["crop"]), (150, 150), interpolation=cv2.INTER_AREA)
            data = base64.b64encode(cv2.imencode(".jpg", small)[1]).decode()
            picture = f'<img alt="Face at {frame["seconds"]:.1f} seconds" src="data:image/jpeg;base64,{data}">'
            score = f'{frame["fake"]:.0%}'
            low, high = not_sure
            colour = COLOURS["AI-Manipulated" if frame["fake"] >= high else "Real" if frame["fake"] < low else "Not sure"]
        cells.append(f'<div class="frame">{picture}<b style="background:{colour}">{score}</b>{frame["seconds"]:.1f} s</div>')
    return f'<div class="strip" tabindex="0" role="group" aria-label="Fake score of every checked frame">{"".join(cells)}</div>'


# ---------- Results ----------

def show_video(upload):
    """Analyse an uploaded video and draw its results."""
    # OpenCV can only read videos from disk, so we save the upload for a moment.
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"video{Path(upload.name).suffix}"
        path.write_bytes(upload.getvalue())
        try:
            with st.spinner("Checking the video frame by frame..."):
                result = analyse_video(path, face_detector, video_classifier)
        except ValueError as error:
            st.error(f"{error} Please upload an MP4, MOV, AVI, WEBM or MKV video.")
            return

    left, right = st.columns(2, gap="large")
    left.video(upload)
    with right:
        st.html(verdict_html(result["label"]))
        if result["fake"] is not None:
            st.html(scale_html(result["fake"], video_classifier.not_sure))
            st.write("The needle shows the average Fake score of all checked frames.")
        if result["reason"]:
            st.write(result["reason"])
        st.write(f"A clear face was found in {result['used']} of {len(result['frames'])} checked frames.")

    usable = [frame for frame in result["frames"] if frame["fake"] is not None]
    if not usable:
        return
    st.subheader("Frame by frame")
    st.html(strip_html(result["frames"], video_classifier.not_sure))
    st.subheader("Most suspicious frames")
    worst = sorted(usable, key=lambda frame: frame["fake"], reverse=True)[:3]
    for column, frame in zip(st.columns(3), worst):
        column.image(to_rgb(frame["boxed"]), caption=f"{frame['seconds']:.1f} s, Fake score {frame['fake']:.0%}")


def show_photo(upload):
    """Analyse an uploaded photo and draw one card per face."""
    try:
        image = read_image(upload)
    except ValueError:
        st.error("This file could not be opened as an image. Please upload a JPG, PNG, WEBP or BMP photo.")
        return
    with st.spinner("Looking for faces..."):
        result = analyse_image(image, face_detector, classifier)
    faces = result["faces"]
    if not faces:
        st.image(to_rgb(image), width=480)
        st.warning("No face was found, so there is nothing to check. "
                   "Try a photo where the face is larger, well lit and facing the camera.")
        return

    left, right = st.columns(2, gap="large")
    left.image(to_rgb(result["boxed"]))
    with right:
        labels = [face["label"] for face in faces]
        st.subheader(f"{len(faces)} face{'s' if len(faces) > 1 else ''} checked")
        for name in COLOURS:
            if name in labels:
                count = f": {labels.count(name)}" if len(faces) > 1 else ""
                st.html(verdict_html(name, small=len(faces) > 1, extra=count))
    for number, face in enumerate(faces, 1):
        with st.container(border=True):
            picture, answer = st.columns([1, 4], vertical_alignment="center")
            picture.image(face["crop"], caption=f"Face {number}")
            with answer:
                st.html(verdict_html(face["label"], small=True))
                if not face["too_small"]:                  # a small face gets no score: it would mislead
                    st.html(scale_html(face["fake"], classifier.not_sure))
                if face["reason"]:
                    st.write(face["reason"])


def show_guide():
    """How to read an answer, how the app works, and how often it is right."""
    st.subheader("How to read the answer")
    st.html(scale_html(0.5, video_classifier.not_sure))
    st.write("The needle is the Fake score. On the left the face looks real, on the right it looks edited or made "
             "by AI. In the middle the app says Not sure instead of guessing.")


def show_about():
    with st.expander("How it works and how often it is right"):
        st.markdown(
            "1. MediaPipe BlazeFace finds every face.\n"
            f"2. Each face is cut out as a square: {1 + CROP_MARGIN:.1f} times the face box for photos, "
            f"{1 + video_classifier.margin:.1f} times for videos.\n"
            f"3. A Vision Transformer gives it a Fake score. Photos use **{classifier.name}**, "
            f"videos use **{video_classifier.name}**.\n"
            f"4. Photos: below {classifier.not_sure[0]:.0%} is Real, {classifier.not_sure[1]:.0%} or more is "
            f"AI-Manipulated. Faces smaller than {MIN_FACE} pixels are Not sure.\n"
            f"5. Videos: up to {FRAMES} frames are checked and averaged. Below {video_classifier.not_sure[0]:.0%} is "
            f"Real, {video_classifier.not_sure[1]:.0%} or more is AI-Manipulated.\n\n"
            "On new test videos, the video model was right on 88% of FaceForensics++ and 77% of Celeb-DF, a dataset it "
            "never trained on. Heavily compressed videos are harder: 72% and 67%."
        )
    st.caption("The app can be wrong, especially on webcam clips, forwarded videos and new kinds of fakes. "
               "Treat the answer as a hint, not proof.")


# ---------- The page ----------

face_detector, classifier, video_classifier = load_models()
is_video = upload is not None and Path(upload.name).suffix.lower().lstrip(".") in VIDEO_TYPES
if is_video and video_classifier is classifier:
    st.warning("The video model could not be downloaded, so the weaker photo model is checking this video. "
               "Restart the app with an internet connection to fix this.")
if upload is None:
    show_guide()
elif is_video:
    show_video(upload)
else:
    show_photo(upload)
show_about()
