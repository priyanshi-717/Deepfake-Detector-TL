import cv2
import numpy as np
from face_detector import create_detector, extract_faces
from classifier import classify_face
from PIL import Image


def extract_frames(video_path, num_samples=10):

    if num_samples <= 0:
        raise ValueError("Number of samples must be positive")

    cap = cv2.VideoCapture(video_path)

    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            raise ValueError("No valid frames found")

        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        num_samples = min(num_samples, total_frames)
        # Each sampled BGR frame needs three bytes per pixel.
        if width * height * num_samples * 3 > 240 * 1024**2:
            raise ValueError("Sampled frames exceed the memory budget")

        frame_indices = np.linspace(
            0, total_frames - 1, num_samples, dtype=int
        )

        frames = []

        for idx in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))

            ret, frame = cap.read()

            if ret:
                frames.append((int(idx), frame))

        if not frames:
            raise ValueError("No readable video frames")
        return frames

    finally:
        cap.release()


def classify_video(video_path, num_samples=10,
                   classifier_fn=classify_face,aggregation="mean"):

    frames = extract_frames(video_path, num_samples)

    detector = create_detector()

    frame_results = []

    try:
        for idx, frame in frames:

            faces = extract_faces(frame, detector)

            if not faces:
                continue

            face_scores = []

            for face in faces:

                face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

                face_image = Image.fromarray(face_rgb)

                label, confidence, scores = classifier_fn(face_image)

                face_scores.append(scores["Deepfake"])

            frame_score = max(face_scores)

            frame_results.append({
                "frame_index": idx,
                "faces_detected": len(faces),
                "deepfake_score": frame_score
            })

    finally:
        detector.close()

    if not frame_results:
        return {
            "label": "Inconclusive",
            "deepfake_score": None,
            "realism_score": None,
            "frames_sampled": len(frames),
            "frames_analysed": 0,
            "frame_results": []
        }

    scores = [
        result["deepfake_score"]
        for result in frame_results
    ]

    if aggregation == "mean":

        video_score = float(np.mean(scores))

    elif aggregation == "maximum":

        video_score = float(np.max(scores))

    elif aggregation == "top3":

        video_score = float(
            np.mean(sorted(scores, reverse=True)[:3])
        )

    else:

        raise ValueError("Invalid aggregation method")

    final_label = "Deepfake" if video_score >= 50 else "Realism"

    return {
        "label": final_label,
        "deepfake_score": video_score,
        "realism_score": 100 - video_score,
        "frames_sampled": len(frames),
        "frames_analysed": len(frame_results),
        "frame_results": frame_results
    }


if __name__ == "__main__":

    result = classify_video("test_video.mov", 10)

    print(result)