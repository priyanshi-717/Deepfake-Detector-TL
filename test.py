import os
import cv2
from Image_processing import load_image, detect_and_extract_faces
from video_processing import extract_video_faces
from model import load_model, predict_face, aggregate_predictions

# Enter the path of your input image or video
input_path = "data/test.jpg"
# Supported file formats
image_extensions = [".jpg", ".jpeg", ".png", ".webp"]
video_extensions = [".mp4", ".avi", ".mov", ".mkv"]

# Folder to save cropped faces
output_dir = "outputs/faces"
os.makedirs(output_dir, exist_ok=True)
# Get the file extension
file_extension = os.path.splitext(input_path)[1].lower()

# Step 1: Identify input type and extract faces
if file_extension in image_extensions:
    print("\nInput Type: IMAGE")
    # Load image
    img_rgb = load_image(input_path)
    # Detect and extract faces
    faces, boxes = detect_and_extract_faces(img_rgb)
elif file_extension in video_extensions:
    print("\nInput Type: VIDEO")
    # Extract faces from sampled video frames
    faces = extract_video_faces(input_path, sample_rate=30)
else:
    raise ValueError("Unsupported file format!")

# Step 2: Check whether any faces were detected
print("\nTotal Faces Detected:", len(faces))
if len(faces) == 0:
    print("No faces detected!")
    exit()

# Step 3: Save cropped face images
for i, face in enumerate(faces):
    output_path = os.path.join(output_dir, f"face_{i + 1}.jpg")
    # Convert RGB to BGR before saving
    face_bgr = cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, face_bgr)
    print(f"Saved cropped face: {output_path}")

# Step 4: Load the pretrained model
image_processor, model, device = load_model()

# Step 5: Predict each extracted face
results = []
for i, face in enumerate(faces):
    print(f"\n========== FACE {i+1} ==========")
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

# Step 6: Display final results
print("\n========== FINAL RESULTS ==========")
print("Input File:", input_path)
print("Input Type:", file_extension)
print("Total Faces Classified:", len(results))
for label in ["Real", "Fake"]:
    count = sum(
        1 for result in results
        if result["label"] == label
    )
    print(f"{label} Faces:", count)

# Step 7: Aggregate predictions
summary = aggregate_predictions(results)
print("\n========== OVERALL ANALYSIS ==========")
print("Majority Prediction:", summary["majority_prediction"])
print("Average Prediction:", summary["average_prediction"])
print(
    "Average Fake Score:",
    round(summary["average_fake_score"], 2),
    "%"
)
print(
    "Average Real Score:",
    round(summary["average_real_score"], 2),
    "%"
)
print("\nAnalysis Completed!")
