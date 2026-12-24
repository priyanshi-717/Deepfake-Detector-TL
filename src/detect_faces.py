from pathlib import Path
import cv2


def detect_and_save_faces(
    frames_dir: str = "outputs/frames",
    faces_dir: str = "outputs/faces",
    padding_ratio: float = 0.2,
    fallback_to_full_frame: bool = True,
) -> int:
    in_dir = Path(frames_dir)
    out_dir = Path(faces_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise RuntimeError(f"Haar cascade load nahi hua: {cascade_path}")

    frame_files = sorted(in_dir.glob("frame_*.jpg"))
    saved_crops = 0

    for frame_path in frame_files:
        img = cv2.imread(str(frame_path))
        if img is None:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
        )

        if len(faces) == 0:
            if fallback_to_full_frame:
                out_name = f"{frame_path.stem}_full.jpg"
                cv2.imwrite(str(out_dir / out_name), img)
                saved_crops += 1
            continue

        h, w, _ = img.shape
        for idx, (x, y, fw, fh) in enumerate(faces):
            pad_w = int(fw * padding_ratio)
            pad_h = int(fh * padding_ratio)

            x1 = max(0, x - pad_w)
            y1 = max(0, y - pad_h)
            x2 = min(w, x + fw + pad_w)
            y2 = min(h, y + fh + pad_h)

            face_crop = img[y1:y2, x1:x2]
            out_name = f"{frame_path.stem}_face_{idx:02d}.jpg"
            cv2.imwrite(str(out_dir / out_name), face_crop)
            saved_crops += 1

    return saved_crops


if __name__ == "__main__":
    total = detect_and_save_faces(fallback_to_full_frame=True)
    print(f"Saved {total} crops (faces or full-frame fallback) to outputs/faces")