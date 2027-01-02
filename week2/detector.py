import torch
from PIL import Image
from pathlib import Path
import time
import cv2
import numpy as np
import sys
import time
import torch.nn as nn
from torchvision import models, transforms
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
CUSTOM_MODELS_DIR = ROOT_DIR / "week3" / "models"

AVAILABLE_MODELS = {
    "ResNet-18": "resnet18",
    "EfficientNet-B0": "efficientnet_b0",
    "Vision Transformer": "vit"
}
def get_available_models():

    available = {}
    unavailable = {}

    for display_name, model_name in AVAILABLE_MODELS.items():

        if model_name == "vit":
            available[display_name] = model_name
            continue

        checkpoint_path = (
            CUSTOM_MODELS_DIR
            / f"{model_name}_inference.pth"
        )

        if checkpoint_path.is_file():
            available[display_name] = model_name

        else:
            unavailable[display_name] = checkpoint_path

    return available, unavailable
CLASS_MAPPING = {
    0: "Real",
    1: "Fake"
}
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

def load_custom_model(model_name):

    checkpoint_path = (
        CUSTOM_MODELS_DIR
        / f"{model_name}_inference.pth"
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model weights not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    if checkpoint["model_name"] != model_name:
        raise ValueError("Checkpoint architecture mismatch")

    if checkpoint["class_mapping"] != CLASS_MAPPING:
        raise ValueError("Checkpoint label mapping mismatch")

    if model_name == "resnet18":

        model = models.resnet18(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features, 2
        )

    elif model_name == "efficientnet_b0":

        model = models.efficientnet_b0(weights=None)

        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features, 2
        )

    else:
        raise ValueError(
            f"Unsupported model: {model_name}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    image_size = checkpoint["image_size"]

    processor = transforms.Compose([
        transforms.Resize(
            (image_size, image_size)
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            checkpoint["mean"],
            checkpoint["std"]
        )
    ])

    print(f"Loaded custom model: {model_name}")

    return processor, model

def load_classifier(model_name="vit"):

    if model_name == "vit":
        return load_model()

    elif model_name in [
        "resnet18",
        "efficientnet_b0"
    ]:
        return load_custom_model(model_name)

    else:
        raise ValueError(
            f"Unknown classifier: {model_name}"
        )

def predict_image(image, processor, model, verbose=False):

    image = image.convert("RGB")

    device = next(model.parameters()).device

    is_huggingface = hasattr(model, "config")

    # Model-specific preprocessing
    if is_huggingface:

        inputs = processor(
            images=image,
            return_tensors="pt"
        ).to(device)

        input_shape = inputs["pixel_values"].shape

    else:

        inputs = processor(image)
        inputs = inputs.unsqueeze(0).to(device)

        input_shape = inputs.shape

    # Model inference
    start_time = time.perf_counter()

    with torch.inference_mode():

        if is_huggingface:
            logits = model(**inputs).logits

        else:
            logits = model(inputs)

        probabilities = torch.softmax(
            logits, dim=-1
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)

    inference_time = (
        time.perf_counter() - start_time
    )

    predicted_class = probabilities.argmax(
        dim=-1
    ).item()

    if is_huggingface:
        class_mapping = model.config.id2label

    else:
        class_mapping = CLASS_MAPPING

    label = class_mapping[predicted_class]

    confidence = probabilities[
        0, predicted_class
    ].item()

    class_probabilities = {
        class_mapping[i]: probability.item()
        for i, probability
        in enumerate(probabilities[0])
    }

    if verbose:

        print("\n----- INFERENCE DETAILS -----")
        print("Original image size:", image.size)
        print("Input tensor shape:", input_shape)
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

def aggregate_video_scores(
    fake_scores,
    method="mean",
    threshold=0.5
):

    supported_methods = [
        "mean",
        "majority",
        "maximum"
    ]

    if method not in supported_methods:
        raise ValueError(
            f"Unknown aggregation method: {method}"
        )

    if len(fake_scores) == 0:
        return {
            "label": "Inconclusive",
            "fake_score": None
        }

    scores = np.asarray(
        fake_scores,
        dtype=float
    )

    if method == "mean":

        final_score = float(np.mean(scores))

    elif method == "majority":

        final_score = float(
            np.mean(scores > threshold)
        )

    else:

        final_score = float(np.max(scores))

    # Majority voting uses a 50% vote threshold
    decision_threshold = (
        0.5 if method == "majority"
        else threshold
    )

    if method == "majority" and final_score == 0.5:

        label = "Inconclusive"

    else:

        label = (
            "Fake"
            if final_score > decision_threshold
            else "Real"
        )

    return {
        "label": label,
        "fake_score": final_score
    }

def analyze_video(
    video_path,
    face_detector,
    processor,
    model,
    num_frames=24,
    padding=0.2,
    threshold=0.5,
    progress_callback=None,
    aggregation="mean"
):

    start_time = time.perf_counter()

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video.")

    try:

        fps = cap.get(cv2.CAP_PROP_FPS)

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if fps <= 0 or total_frames <= 0:
            raise ValueError("Invalid video metadata.")

        duration = total_frames / fps

        # Select evenly spaced frames
        frame_indices = np.linspace(
            0,
            total_frames - 1,
            min(num_frames, total_frames),
            dtype=int
        )

        frame_results = []
        total_faces = 0
        fake_faces = 0

        for index, frame_number in enumerate(
            frame_indices
        ):

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(frame_number)
            )

            success, frame = cap.read()

            if success:

                # OpenCV BGR -> RGB
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                image = Image.fromarray(rgb_frame)

                result = analyze_image(
                    image,
                    face_detector,
                    processor,
                    model,
                    padding=padding
                )

                faces = result["faces"]

                frame_fake_score = None

                if faces:

                    fake_scores = [
                        next(
                            float(probability)
                            for name, probability
                            in face["probabilities"].items()
                            if name.lower() == "fake"
                        )
                        for face in faces
                    ]

                    frame_fake_score = max(fake_scores)

                    total_faces += len(faces)

                    fake_faces += sum(
                        score > threshold
                        for score in fake_scores
                    )

                
                frame_results.append({
                    "frame_number": int(frame_number),

                    "timestamp": float(
                        frame_number / fps
                    ),

                    "face_count": len(faces),

                    "fake_score": frame_fake_score,

                    "prediction": (
                        "No face detected"
                        if frame_fake_score is None
                        else (
                            "Fake"
                            if frame_fake_score > threshold
                            else "Real"
                        )
                    ),

                    "faces": faces,

                    "annotated_image": (
                        result["annotated_image"]
                    )
                })


            if progress_callback is not None:

                progress_callback(
                    (index + 1) / len(frame_indices)
                )

    finally:
        cap.release()

    # Exclude frames without detected faces
    valid_frames = [
        frame
        for frame in frame_results
        if frame["fake_score"] is not None
    ]

    suspicious_frames = [
        frame
        for frame in valid_frames
        if frame["fake_score"] > threshold
    ]


    frame_scores = [
        frame["fake_score"]
        for frame in valid_frames
    ]

    aggregation_results = {
        method: aggregate_video_scores(
            frame_scores,
            method=method,
            threshold=threshold
        )
        for method in [
            "mean",
            "majority",
            "maximum"
        ]
    }

    selected_result = aggregation_results[aggregation]

    video_fake_score = selected_result["fake_score"]

    video_label = selected_result["label"]


    return {
        "label": video_label,
        "fake_score": video_fake_score,
        "aggregation": aggregation,
        "aggregation_results": aggregation_results,
        "fps": fps,
        "duration": duration,
        "total_frames": total_frames,
        "requested_frames": len(frame_indices),
        "sampled_frames": len(frame_results),
        "valid_frames": len(valid_frames),
        "suspicious_frames": len(suspicious_frames),
        "total_faces": total_faces,
        "fake_faces": fake_faces,
        "frame_results": frame_results,
        "processing_time": (
            time.perf_counter() - start_time
        )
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

    video_path = input(
        "Enter genuine video path: "
    ).strip().strip('"')

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video.")

    try:
        success, frame = cap.read()

        if not success:
            raise ValueError("Unable to read frame.")

        image = Image.fromarray(
            cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
        )

    finally:
        cap.release()

    face_detector = create_detector(
        str(FACE_MODEL_PATH),
        confidence=0.5
    )

    padding_values = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.5,
        0.75,
        1.0
    ]

    try:

        for model_name in [
            "resnet18",
            "efficientnet_b0",
            "vit"
        ]:

            print("\n" + "=" * 50)
            print("MODEL:", model_name.upper())
            print("=" * 50)

            processor, model = load_classifier(
                model_name
            )

            full_result = predict_image(
                image,
                processor,
                model
            )

            full_score = next(
                p for name, p in
                full_result["probabilities"].items()
                if name.lower() == "fake"
            )

            print(
                f"Full frame | "
                f"Fake score: {full_score:.2%}"
            )

            for padding_value in padding_values:

                result = analyze_image(
                    image,
                    face_detector,
                    processor,
                    model,
                    padding=padding_value
                )

                for face in result["faces"]:

                    fake_score = next(
                        p for name, p in
                        face["probabilities"].items()
                        if name.lower() == "fake"
                    )

                    print(
                        f"Padding: {padding_value:.2f} | "
                        f"Crop: {face['face'].size} | "
                        f"{face['label']} | "
                        f"Fake score: {fake_score:.2%}"
                    )

                if not result["faces"]:
                    print("No face detected.")

            del processor, model

    finally:
        face_detector.close()





