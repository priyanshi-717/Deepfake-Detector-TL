
import cv2
import matplotlib.pyplot as plt
from tkinter import Tk, filedialog
import numpy as np
import os

# 1. Create Tkinter window
root = Tk()
root.withdraw()

# 2. Select video
video_path = filedialog.askopenfilename(
    title="Select a Video",
    filetypes=[
        ("Video files", "*.mp4 *.avi *.mov *.mkv"),
        ("All files", "*.*")
    ]
)

if not video_path:
    print("No video selected.")
    exit()

# 3. Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Cannot open video.")
    exit()

print("Video opened successfully!")

# 4. Get video properties
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

duration = total_frames / fps if fps > 0 else 0

print("FPS:", fps)
print("Total frames:", total_frames)
print("Duration:", duration, "seconds")

# 5. Create directory for saving frames
output_dir = os.path.join(
    os.path.dirname(__file__),
    "extracted_frames"
)

os.makedirs(output_dir, exist_ok=True)

# 6. Select 20 evenly spaced frames
num_frames = min(20, total_frames)

frame_positions = np.linspace(
    0,
    total_frames - 1,
    num_frames,
    dtype=int
)

frames = []

# 7. Extract and save frames
for frame_number in frame_positions:

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))

    ret, frame = cap.read()

    if not ret:
        print("Could not read frame:", frame_number)
        continue

    # Convert BGR to RGB for display
    frame_rgb = cv2.cvtColor(
        frame, cv2.COLOR_BGR2RGB
    )

    # Resize frame
    frame_resized = cv2.resize(
        frame_rgb, (224, 224)
    )

    frames.append(frame_resized)

    # Save resized frame
    filename = f"frame_{frame_number:03d}.jpg"
    save_path = os.path.join(output_dir, filename)

    cv2.imwrite(
        save_path,
        cv2.cvtColor(frame_resized, cv2.COLOR_RGB2BGR)
    )

    print("Saved:", filename)

# 8. Display extracted frames
if frames:

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))

    for i, frame in enumerate(frames):
        axes.flat[i].imshow(frame)
        axes.flat[i].set_title(
            f"Frame {frame_positions[i]}"
        )
        axes.flat[i].axis("off")

    for i in range(len(frames), 20):
        axes.flat[i].axis("off")

    plt.tight_layout()
    plt.show()

# 9. Release video
cap.release()

print("Frames extracted:", len(frames))
print("Frames saved in:", output_dir)
print("Video processing completed!")

