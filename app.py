"""Local Streamlit interface for the image detection pipeline."""

from collections.abc import Callable
from hashlib import sha256
from io import BytesIO
from threading import Lock

from PIL import Image
import streamlit as st

from src.classifier import ArtifactError, FaceClassifier, InferenceError, ModelLoadError
from src.image_pipeline import ImageDetectionPipeline, ImageDetectionResult
from src.preprocessing import FaceDetectionError, FaceDetector, ImageProcessingError, decode_image
from src.preprocessing.image_processor import RGBImage

MAX_UPLOAD_MIB = 4
MAX_IMAGE_SIDE = 2048
MAX_IMAGE_PIXELS = 2_000_000
MAX_FACES = 10
RESULT_KEY = "image_analysis"
PREVIEW_KEY = "verified_image"


def validate_dimensions(width: int, height: int) -> None:
    if (
        min(width, height) < 1
        or max(width, height) > MAX_IMAGE_SIDE
        or width * height > MAX_IMAGE_PIXELS
    ):
        raise ImageProcessingError("Use an image up to 2,048 pixels per side and 2 megapixels.")


def validate_upload(encoded: memoryview) -> None:
    """Check the format and dimensions before OpenCV allocates pixel arrays."""
    if not 0 < encoded.nbytes <= MAX_UPLOAD_MIB * 1024**2:
        raise ImageProcessingError(f"Choose a nonempty image up to {MAX_UPLOAD_MIB} MiB.")
    try:
        with Image.open(BytesIO(encoded), formats=("JPEG", "PNG")) as header:
            width, height = header.size
    except Image.DecompressionBombError as exc:
        raise ImageProcessingError("The image dimensions exceed the application limits.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise ImageProcessingError("Choose a readable JPEG or PNG image.") from exc
    validate_dimensions(width, height)


def decode_preview(encoded: memoryview) -> RGBImage:
    image = decode_image(encoded)
    height, width = image.shape[:2]
    validate_dimensions(width, height)
    return image


@st.cache_resource
def get_resources() -> tuple[ImageDetectionPipeline, Lock]:
    detector = FaceDetector(max_faces=MAX_FACES)
    classifier = FaceClassifier()
    return ImageDetectionPipeline(detector, classifier), Lock()


def show_faces(result: ImageDetectionResult) -> None:
    if not result.faces:
        st.info("No faces detected. No prediction was made.")
        return

    st.subheader("Face predictions")
    for index, face in enumerate(result.faces, start=1):
        real = face.scores.real_score
        fake = face.scores.fake_score
        with st.container(border=True):
            picture, details = st.columns([1, 2])
            picture.image(face.crop.image, width="stretch")
            details.markdown(f"**Face {index}**")
            if real == fake:
                details.write("Model prediction: Tie (equal scores)")
            else:
                label = "Real" if real > fake else "Fake"
                details.write(f"Model prediction: {label}")
            real_column, fake_column = details.columns(2)
            real_column.metric("Real score", f"{real:.4f}")
            fake_column.metric("Fake score", f"{fake:.4f}")


def clear_result() -> None:
    st.session_state.pop(RESULT_KEY, None)


def clear_upload() -> None:
    clear_result()
    st.session_state.pop(PREVIEW_KEY, None)


def render_app(
    resources: Callable[[], tuple[ImageDetectionPipeline, Lock]] = get_resources,
) -> None:
    st.set_page_config(page_title="Image Deepfake Detector", layout="centered")
    st.title("Image Deepfake Detector")
    st.write("Upload a JPEG or PNG to inspect Real and Fake model scores for each detected face.")
    st.caption(
        f"Up to {MAX_FACES} faces are analyzed. Model scores are not calibrated "
        "probabilities or proof of authenticity."
    )
    upload = st.file_uploader(
        "Upload an image", type=["jpg", "jpeg", "png"], max_upload_size=MAX_UPLOAD_MIB,
        help="Up to 4 MiB, 2,048 pixels per side and 2 megapixels.",
        on_change=clear_upload,
    )
    if upload is None:
        clear_upload()
        return

    with upload.getbuffer() as encoded:
        try:
            validate_upload(encoded)
        except ImageProcessingError as exc:
            clear_upload()
            st.error(str(exc))
            return

        fingerprint = sha256(encoded).digest()
        previous = st.session_state.get(RESULT_KEY)
        result = None
        if previous is not None and previous[0] == fingerprint:
            result = previous[1]
        else:
            clear_result()
        del previous

        original = None
        if st.session_state.get(PREVIEW_KEY) != fingerprint:
            try:
                original = decode_preview(encoded)
            except ImageProcessingError as exc:
                clear_upload()
                st.error(f"The image could not be decoded within the upload limits. {exc}")
                return
            st.session_state[PREVIEW_KEY] = fingerprint

        if st.button("Analyze Image", type="primary"):
            clear_result()
            result = None
            original = None
            try:
                with st.spinner("Analyzing image…"):
                    pipeline, lock = resources()
                    with lock:
                        result = pipeline.process(encoded)
            except (FileNotFoundError, ArtifactError):
                st.error("A required local model artifact is missing or failed verification. Check the setup guide.")
            except ModelLoadError:
                st.error("The classifier could not initialize. Check the local CPU environment and model setup.")
            except (FaceDetectionError, InferenceError):
                st.error("Face detection or classification failed. No predictions are available for this analysis.")
            except ImageProcessingError:
                clear_upload()
                st.error("The image could not be decoded as a supported JPEG or PNG.")
                return
            else:
                st.session_state[RESULT_KEY] = (fingerprint, result)

        try:
            if result is not None:
                original = result.image
            elif original is None:
                original = decode_preview(encoded)
        except ImageProcessingError:
            clear_upload()
            st.error("The image could not be decoded as a supported JPEG or PNG.")
            return

        st.image(original, caption="Original image", width="stretch")
        if result is not None:
            show_faces(result)


if __name__ == "__main__":
    render_app()
