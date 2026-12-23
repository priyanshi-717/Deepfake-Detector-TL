import os
import sys
import cv2
from frames import extract_frames
from faces import FaceCropper


def video_to_faces(video_path, out_dir="data/faces", every_n=10, max_frames=30):
    os.makedirs(out_dir, exist_ok=True)
    cropper = FaceCropper()
    frames = extract_frames(video_path, every_n=every_n, max_frames=max_frames)

    saved, frames_without_face = 0, 0
    for f_idx, frame in enumerate(frames):
        faces = cropper.crop(frame)
        if not faces:
            frames_without_face += 1
        for c_idx, face in enumerate(faces):
            cv2.imwrite(f"{out_dir}/frame{f_idx:03d}_face{c_idx}.jpg", face)
            saved += 1

    print(f"Frames processed: {len(frames)}")
    print(f"Frames with no face found: {frames_without_face}")
    print(f"Face crops saved: {saved} -> {out_dir}")


if __name__ == "__main__":
    video = sys.argv[1] if len(sys.argv) > 1 else "data/sample.mp4"
    video_to_faces(video)