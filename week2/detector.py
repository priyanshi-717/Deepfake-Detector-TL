import torch
from PIL import Image
from pathlib import Path
import time
import cv2
import numpy as np
import sys
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification
)
ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR / "week1"))

from face_extraction import (
    create_detector,
    detect_faces,
    crop_face
)

FACE_MODEL_PATH = (
    ROOT_DIR / "week1" / "models"
    / "blaze_face_short_range.tflite"
)

MODEL_ID = "dima806/deepfake_vs_real_image_detection"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
def load_model(model_id=MODEL_ID):

    print("Loading image processor...")

    processor = AutoImageProcessor.from_pretrained(
        model_id
    )

    print("Loading deepfake detection model...")

    model = AutoModelForImageClassification.from_pretrained(
        model_id,
        use_safetensors=True
    )

    model = model.to(DEVICE)
    model.eval()

    return processor, model

def predict_image(image, processor, model, verbose=False):
    image = image.convert("RGB")
    inputs = processor(
        images=image,
        return_tensors="pt"
    )
    inputs = inputs.to(DEVICE)

    # Perform model inference
    start_time = time.perf_counter()

    with torch.inference_mode():
        outputs = model(**inputs)

    inference_time = time.perf_counter() - start_time

    #  Extract logits
    logits = outputs.logits

    #  Calculate probabilities
    probabilities = torch.softmax(logits, dim=-1)

    #  Find the predicted class
    predicted_class = probabilities.argmax(dim=-1).item()

    #  Retrieve the class label
    label = model.config.id2label[predicted_class]

    #  Calculate confidence
    confidence = probabilities[0, predicted_class].item()

    #  Store probabilities for all classes
    class_probabilities = {
        model.config.id2label[i]: probability.item()
        for i, probability in enumerate(probabilities[0])
    }

    # Optional debugging information
    if verbose:
        print("\n----- INFERENCE DETAILS -----")
        print("Original image size:", image.size)
        print("Input tensor shape:", inputs["pixel_values"].shape)
        print("Input tensor dtype:", inputs["pixel_values"].dtype)
        print("Logits:", logits)
        print("Probabilities:", probabilities)
        print("Predicted class:", predicted_class)

    return {
        "label": label,
        "confidence": confidence,
        "probabilities": class_probabilities,
        "inference_time": inference_time
    }

def analyze_image(
    image,
    face_detector,
    processor,
    model,
    padding=0.2
):

    start_time = time.perf_counter()

    # Convert PIL RGB image to OpenCV BGR
    image_rgb = np.array(image.convert("RGB"))
    image_bgr = cv2.cvtColor(
        image_rgb, cv2.COLOR_RGB2BGR
    )

    # Detect faces using Week 1 pipeline
    detections = detect_faces(
        image_bgr, face_detector
    )

    annotated = image_bgr.copy()
    results = []

    for detection in detections:

        bbox = detection.bounding_box

        # Extract padded face
        face = crop_face(
            image_bgr, bbox, padding
        )

        if face is None or face.size == 0:
            continue

        # Convert cropped face to PIL RGB
        face_rgb = cv2.cvtColor(
            face, cv2.COLOR_BGR2RGB
        )

        face_pil = Image.fromarray(face_rgb)

        # Classify the extracted face
        prediction = predict_image(
            face_pil, processor, model
        )

        label = prediction["label"]
        confidence = prediction["confidence"]

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        color = (
            (0, 0, 255)
            if label.lower() == "fake"
            else (0, 180, 0)
        )

        face_id = len(results) + 1

        # Draw bounding box
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        text = (
            f"Face {face_id}: "
            f"{label} {confidence * 100:.1f}%"
        )

        cv2.putText(
            annotated,
            text,
            (max(0, x), max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        results.append({
            "face_id": face_id,
            "face": face_pil,
            "bbox": (x, y, w, h),
            "detection_confidence":
                detection.categories[0].score,
            **prediction
        })

    annotated_rgb = cv2.cvtColor(
        annotated, cv2.COLOR_BGR2RGB
    )

    return {
        "annotated_image":
            Image.fromarray(annotated_rgb),
        "faces": results,
        "face_count": len(results),
        "processing_time":
            time.perf_counter() - start_time
    }

def test_images(image_paths, processor, model):

    print("\n----- MULTIPLE IMAGE TESTING -----")

    for image_path in image_paths:

        image_path = Path(image_path)

        if not image_path.is_file():
            print(f"\nImage not found: {image_path.name}")
            continue

        with Image.open(image_path) as image:
            result = predict_image(
                image, processor, model
            )

        print(f"\nImage: {image_path.name}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence'] * 100:.2f}%")

        for label, probability in result["probabilities"].items():
            print(f"{label}: {probability * 100:.2f}%")

        print(f"Inference time: {result['inference_time']:.3f}s")

if __name__ == "__main__":

    processor, model = load_model()
    print("\n----- IMAGE PROCESSOR -----")

    print("Processor type:", type(processor).__name__)
    print("Resize:", processor.do_resize)
    print("Target size:", processor.size)
    print("Rescale:", processor.do_rescale)
    print("Rescale factor:", processor.rescale_factor)
    print("Normalize:", processor.do_normalize)
    print("Image mean:", processor.image_mean)
    print("Image std:", processor.image_std)

    print("\n----- MODEL INFORMATION -----")

    print("Model ID:", MODEL_ID)
    print("Device:", DEVICE)
    print("Architecture:", model.config.model_type)
    print("Image size:", model.config.image_size)
    print("Patch size:", model.config.patch_size)
    print("Hidden size:", model.config.hidden_size)
    print("Encoder layers:", model.config.num_hidden_layers)
    print("Attention heads:", model.config.num_attention_heads)
    print("Number of classes:", model.config.num_labels)
    print("Class labels:", model.config.id2label)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Total parameters: {total_params:,}")

    print("\nModel loaded successfully!")

    # Locate our existing sample image
    image_path = (
        Path(__file__).resolve().parents[1]
        / "week1"
        / "sample_inputs"
        / "fake2.jpg"
    )

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    with Image.open(image_path) as image:

        result = predict_image(
            image,
            processor,
            model,
            verbose=True
        )

    print("\n----- PREDICTION RESULT -----")

    print("Image:", image_path.name)
    print("Prediction:", result["label"])
    print(f"Confidence: {result['confidence'] * 100:.2f}%")

    print("\nClass probabilities:")

    for label, probability in result["probabilities"].items():
        print(f"{label}: {probability * 100:.2f}%")

    print(f"\nInference time: {result['inference_time']:.3f} seconds")

    sample_dir = (
        Path(__file__).resolve().parents[1]
        / "week1"
        / "sample_inputs"
    )

    test_paths = [
    sample_dir / "sample3.jpg",
    sample_dir / "sample3_crop.png",

    sample_dir / "sample2.jpeg",
    sample_dir / "sample2_crop.png",

    sample_dir / "fake1.jpg",
    sample_dir / "fake1_crop.png",

    sample_dir / "fake2.jpg",
    sample_dir / "fake2_crop.png"
]

    test_images(test_paths, processor, model)



