
import cv2
from Image_processing import detect_and_extract_faces
from model import load_model, predict_face

def extract_frames(video_path, sample_rate=30):
    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero!")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Could not open video!")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("Video FPS:", fps)
    print("Total Frames:", total_frames)
    print("Video Duration:", total_frames / fps, "seconds")
    frames = []
    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % sample_rate == 0:
            frame_rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )
            frames.append(frame_rgb)
        frame_count += 1
    cap.release()
    print("Extracted Frames:", len(frames))
    return frames

def extract_video_faces(video_path, sample_rate=30):
    # Extract frames from video
    frames = extract_frames(video_path, sample_rate)
    all_faces = []
    # Process each extracted frame
    for frame_index, frame in enumerate(frames):
        print(f"\nProcessing frame {frame_index + 1}")
        # Detect and extract faces
        faces, boxes = detect_and_extract_faces(frame)
        print("Faces detected:", len(faces))
        # Store extracted faces
        for face in faces:
            all_faces.append(face)
    print("\nTotal extracted faces:", len(all_faces))
    return all_faces

def predict_video_faces(video_path, sample_rate=30):
    # Extract all faces from the video
    all_faces = extract_video_faces(video_path, sample_rate)
    # Load the pretrained model
    image_processor, model, device = load_model()
    results = []
    # Predict each extracted face
    for i, face in enumerate(all_faces):
        print(f"\nPredicting Face {i+1}")
        result = predict_face(
            face,
            image_processor,
            model,
            device
        )
        results.append(result)
        print("Prediction:", result["label"])
        print("Fake Score:", round(result["fake_score"], 2), "%")
        print("Real Score:", round(result["real_score"], 2), "%")
    return results
