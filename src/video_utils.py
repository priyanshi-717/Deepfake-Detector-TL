"""Video utilities: open a video and extract frames."""

import os
import cv2
import matplotlib .pyplot as plt


def extract_frames(video_path, output_dir, every_n_seconds=1.0):
    """Save one frame every `every_n_seconds` seconds. Returns the list of saved paths."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)       # TODO 1
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps * every_n_seconds))            # TODO 2

    saved = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:                 # TODO 3 video ended
            break

        if frame_idx % interval == 0:                        # TODO 4
            path = os.path.join(output_dir, f"frame_{frame_idx:05d}.jpg")
            cv2.imwrite(path, frame)
            saved.append(path)

        frame_idx += 1

    cap.release()
    return saved


if __name__ == "__main__":
    paths = extract_frames("data/sample_videos/test.mp4", "outputs/frames", every_n_seconds=1.0)
    print(f"Saved {len(paths)} frames")
    # TODO 5: show first 3 saved frames with matplotlib (remember BGR -> RGB)
    for i, p in enumerate(paths[:3]):
        img = cv2.imread(p)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        plt.subplot(1, 3, i + 1)
        plt.imshow(rgb)
        plt.title(os.path.basename(p))
        plt.axis("off")
    plt.show()