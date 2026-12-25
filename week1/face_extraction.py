import cv2
import mediapipe as mp
import math
import argparse
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from pathlib import Path
from datetime import datetime


def create_detector(model_path, confidence=0.5):

    base_options = python.BaseOptions(
        model_asset_path=str(model_path)
    )

    options = vision.FaceDetectorOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=confidence
    )

    return vision.FaceDetector.create_from_options(options)

def detect_faces(image, detector):

    rgb_image = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_image
    )

    result = detector.detect(mp_image)

    return result.detections

def draw_detections(image, detections):

    annotated = image.copy()

    height, width = image.shape[:2]

    for detection in detections:

        bbox = detection.bounding_box

        x = bbox.origin_x
        y = bbox.origin_y
        w = bbox.width
        h = bbox.height

        confidence = detection.categories[0].score

        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated,
            f"Face: {confidence:.2f}",
            (x, max(20, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        for keypoint in detection.keypoints:

            kx = int(keypoint.x * width)
            ky = int(keypoint.y * height)

            cv2.circle(
                annotated,
                (kx, ky),
                4,
                (0, 0, 255),
                -1
            )

    if not detections:
        label = "No faces detected"
    else:
        label = f"Faces: {len(detections)}"

    cv2.putText(
        annotated,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    return annotated

def crop_face(image, bbox, padding=0.2):

    if padding < 0:
        raise ValueError("Padding cannot be negative.")

    height, width = image.shape[:2]

    x = bbox.origin_x
    y = bbox.origin_y
    w = bbox.width
    h = bbox.height

    if w <= 0 or h <= 0:
        return None

    pad_x = int(w * padding)
    pad_y = int(h * padding)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)

    x2 = min(width, x + w + pad_x)
    y2 = min(height, y + h + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()

def extract_faces(image, detections, padding=0.2):

    faces = []

    for detection in detections:

        face = crop_face(
            image,
            detection.bounding_box,
            padding
        )

        if face is not None:

            confidence = detection.categories[0].score

            faces.append({
                "image": face,
                "confidence": confidence
            })

    return faces

def save_faces(faces, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    saved_count = 0

    for i, face_data in enumerate(faces):

        output_path = (
            output_dir /
            f"face_{i + 1:03d}.png"
        )

        if cv2.imwrite(
            str(output_path),
            face_data["image"]
        ):
            saved_count += 1

        else:
            print("Failed to save:", output_path)

    return saved_count

def process_video(
    video_path,
    detector,
    output_dir,
    interval_seconds=1.0,
    padding=0.2
):

    video_path = Path(video_path)
    output_dir = Path(output_dir)

    # Validate sampling interval
    if (
        not math.isfinite(interval_seconds)
        or interval_seconds <= 0
    ):
        raise ValueError(
            "Sampling interval must be positive and finite."
        )

    # Validate padding
    if not math.isfinite(padding) or padding < 0:
        raise ValueError("Invalid padding value.")

    cap = cv2.VideoCapture(str(video_path))

    frame_index = 0
    sampled_frames = 0
    frames_with_faces = 0
    total_detections = 0
    valid_crops = 0
    saved_faces = 0

    try:

        if not cap.isOpened():
            raise RuntimeError("Could not open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not math.isfinite(fps) or fps <= 0:
            raise RuntimeError("Invalid video FPS.")

        frame_interval = max(
            1,
            round(fps * interval_seconds)
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        print("Processing:", video_path.name)
        print("Video FPS:", fps)
        print("Sampling stride:", frame_interval)

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            # Analyze only selected frames
            if frame_index % frame_interval == 0:

                sampled_frames += 1

                timestamp = frame_index / fps

                # Detect faces directly in memory
                detections = detect_faces(
                    frame, detector
                )

                total_detections += len(detections)

                if detections:
                    frames_with_faces += 1

                # Extract padded face crops
                faces = extract_faces(
                    frame,
                    detections,
                    padding
                )

                valid_crops += len(faces)

                # Organize faces by source frame
                frame_dir = (
                    output_dir /
                    f"frame_{frame_index:06d}"
                )

                # Save only when valid faces exist
                saved = 0

                if faces:
                    saved = save_faces(
                        faces, frame_dir
                    )

                saved_faces += saved

                print(
                    f"Frame {frame_index:06d} | "
                    f"Time: {timestamp:.2f}s | "
                    f"Detected: {len(detections)} | "
                    f"Saved: {saved}"
                )

            frame_index += 1

    finally:
        cap.release()

    return {
        "total_frames": frame_index,
        "sampled_frames": sampled_frames,
        "frames_with_faces": frames_with_faces,
        "total_detections": total_detections,
        "valid_crops": valid_crops,
        "saved_faces": saved_faces
    }

def main():

    base_dir = Path(__file__).parent

    model_path = (
        base_dir / "models" /
        "blaze_face_short_range.tflite"
    )

    input_dir = base_dir / "outputs" / "frames"

    annotated_dir = (
        base_dir / "outputs" / "detected_frames"
    )

    faces_dir = (
        base_dir / "outputs" / "extracted_faces"
    )

    if not input_dir.is_dir():
        print("Input frames directory not found.")
        return

    annotated_dir.mkdir(parents=True, exist_ok=True)
    faces_dir.mkdir(parents=True, exist_ok=True)

    supported_formats = {
        ".jpg", ".jpeg", ".png", ".webp"
    }

    images = sorted(
        path for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in supported_formats
    )

    if not images:
        print("No images found.")
        return

    processed = 0
    images_with_faces = 0
    total_detections = 0
    total_valid_crops = 0
    total_saved_faces = 0

    with create_detector(model_path) as detector:

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                print("Skipping:", image_path.name)
                continue

            processed += 1

            # Detect faces
            detections = detect_faces(image, detector)

            total_detections += len(detections)

            if detections:
                images_with_faces += 1

            # Save annotated image
            annotated = draw_detections(
                image, detections
            )

            annotated_path = (
                annotated_dir / image_path.name
            )

            if not cv2.imwrite(
                str(annotated_path), annotated
            ):
                print("Failed to save annotated image.")

            # Extract faces from original image
            faces = extract_faces(
                image,
                detections,
                padding=0.2
            )

            total_valid_crops += len(faces)

            # Separate directory for each input frame
            frame_dir = faces_dir / image_path.name

            frame_dir.mkdir(
                parents=True,
                exist_ok=True
            )

            saved = save_faces(faces, frame_dir)
            total_saved_faces += saved

            print(
                f"{image_path.name}: "
                f"{len(detections)} detected, "
                f"{saved} saved"
            )

    print("\nBatch face extraction completed!")
    print("Images processed:", processed)
    print("Images with faces:", images_with_faces)
    print("Total face detections:", total_detections)
    print("Valid face crops:", total_valid_crops)
    print("Total faces saved:", total_saved_faces)

    if processed > 0:

        coverage = images_with_faces / processed * 100

        print(f"Detection coverage: {coverage:.2f}%")


def cli():

    base_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(
        description="Deepfake face extraction pipeline"
    )

    parser.add_argument(
        "--video",
        type=Path,
        nargs="+",
        default=None,
        help="Paths to one or more input videos"
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Frame sampling interval in seconds"
    )

    parser.add_argument(
        "--padding",
        type=float,
        default=0.2,
        help="Face padding ratio"
    )

    args = parser.parse_args()

    if args.video is None:
        main()
        return

    # Validate arguments
    if (
        not math.isfinite(args.interval)
        or args.interval <= 0
    ):
        parser.error("Interval must be positive and finite.")

    if (
        not math.isfinite(args.padding)
        or args.padding < 0
    ):
        parser.error("Padding must be non-negative and finite.")

    model_path = (
        base_dir / "models" /
        "blaze_face_short_range.tflite"
    )

    if not model_path.is_file():
        parser.error("Face detection model not found.")

    total_saved = 0
    successful_videos = 0
    failed_videos = 0

    # Initialize detector only once
    with create_detector(model_path) as detector:

        for video_path in args.video:

            if not video_path.is_file():

                print("Video not found:", video_path)

                failed_videos += 1
                continue

            run_id = datetime.now().strftime(
                "%Y%m%d_%H%M%S_%f"
            )

            output_dir = (
                base_dir / "outputs" /
                "video_faces" /
                video_path.name /
                run_id
            )

            print("\n" + "=" * 50)
            print("Processing:", video_path.name)
            print("=" * 50)

            try:

                stats = process_video(
                    video_path=video_path,
                    detector=detector,
                    output_dir=output_dir,
                    interval_seconds=args.interval,
                    padding=args.padding
                )

                if stats["total_frames"] == 0:
                    raise RuntimeError(
                        "No decodable video frames."
                    )

                successful_videos += 1
                total_saved += stats["saved_faces"]

                for key, value in stats.items():

                    label = key.replace(
                        "_", " "
                    ).capitalize()

                    print(f"{label}: {value}")

                if stats["sampled_frames"] > 0:

                    coverage = (
                        stats["frames_with_faces"]
                        / stats["sampled_frames"]
                        * 100
                    )

                    print(
                        f"Detection coverage: "
                        f"{coverage:.2f}%"
                    )

                print("Output directory:", output_dir)

            except (
                RuntimeError,
                ValueError,
                OSError,
                cv2.error
            ) as error:

                failed_videos += 1

                print("Error:", error)

    print("\n" + "=" * 50)
    print("BATCH VIDEO PROCESSING SUMMARY")
    print("=" * 50)

    print("Videos provided:", len(args.video))
    print("Successful videos:", successful_videos)
    print("Failed videos:", failed_videos)
    print("Total faces saved:", total_saved)

    if failed_videos > 0:
        raise SystemExit(1)

if __name__ == "__main__":
    cli()
