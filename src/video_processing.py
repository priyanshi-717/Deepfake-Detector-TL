
import cv2
from pathlib import Path
from face_detection import detect_and_crop_faces


def process_video(video_path, output_dir, frame_interval=1):

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        print("Error: Could not open video!")
        return []

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    print("FPS:", fps)
    print("Total frames:", total_frames)

    output_dir = Path(output_dir)

    frames_dir = output_dir / "frames"
    faces_dir = output_dir / "faces"

    frames_dir.mkdir(parents=True, exist_ok=True)
    faces_dir.mkdir(parents=True, exist_ok=True)

    frame_skip = max(1, int(fps * frame_interval))

    frame_count = 0
    saved_count = 0
    total_faces = 0

    extracted_frames = []

    try:
        while True:

            success, frame = video.read()

            if not success:
                break

            if frame_count % frame_skip == 0:

                frame_path = frames_dir / f"frame_{saved_count + 1}.jpg"

                if cv2.imwrite(str(frame_path), frame):

                    extracted_frames.append(frame_path)
                    saved_count += 1

                    # Detect and crop faces from this frame
                    frame_faces_dir = faces_dir / f"frame_{saved_count}"

                    faces = detect_and_crop_faces(
                        frame_path,
                        frame_faces_dir
                    )

                    total_faces += len(faces)

            frame_count += 1

    finally:
        video.release()

    print("Total frames extracted:", saved_count)
    print("Total faces detected:", total_faces)

    return extracted_frames


if __name__ == "__main__":

    frames = process_video(
        "data/sample/videos/sample.mp4",
        "data/processed/video",
        frame_interval=1
    )

    print("Video processing completed!")
