"""Week 3: collect face crops for fine-tuning, one file per source.

Run from the project root (each source can run at the same time as the others):
    python src/collect_faces.py openforensics stylegan fairface lfw webcam
    python src/collect_faces.py dff:wiki dff:insight dff:inpainting dff:text2img

Output: data/faces/<source>.npz with crops, fake (0/1), kind and person. Not uploaded to GitHub.
Every face gets the same crop, size and JPEG quality. Otherwise a model could cheat by
learning "big sharp file = real" instead of looking at the face.
"""
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

from detector import CROP_MARGIN
from face_pipeline import crop_face, detect_faces, extract_frames, load_detector

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "data" / "faces"
PER_KIND = 2500
SIZE, JPEG_QUALITY = 256, 90

DFF_KINDS = {"wiki": "dff_real", "insight": "face_swap", "inpainting": "inpainting", "text2img": "text_to_image"}
# name: (dataset, file, value of "label" that means fake or None when all are real)
TABLES = {
    "openforensics": ("Hemg/deepfake-and-real-images", "data/train-00004-of-00005.parquet", 0),
    "stylegan": ("TheKernel01/140k-Real-and-Fake-Faces", "data/test-00000-of-00002.parquet", 1),
    "fairface": ("HuggingFaceM4/FairFace", "1.25/validation-00000-of-00001-09e3e67bb00ab4ec.parquet", None),
    "lfw": ("bitmind/lfw", "data/train-00000-of-00001.parquet", None),
}


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def prepare(face_detector, image):
    """Crop of the largest face, or None when no face is found."""
    boxes = detect_faces(face_detector, image) if image is not None else []
    if not boxes:
        return None
    crop = crop_face(image, max(boxes, key=lambda b: b[2] * b[3]), size=SIZE, margin=CROP_MARGIN)
    return decode(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1])


def webcam_images():
    """Real webcam footage of one person. Only ever used for testing."""
    for _, frame in extract_frames(ROOT / "data" / "samples" / "head-pose-face-detection-female.mp4"):
        yield frame, 0, "webcam_real", "webcam"


def table_images(name):
    repo, file, fake_label = TABLES[name]
    table = pq.read_table(hf_hub_download(repo, file, repo_type="dataset")).to_pandas()
    is_fake = np.zeros(len(table), int) if fake_label is None else (table["label"] == fake_label).to_numpy(int)
    for value in np.unique(is_fake):
        rows = np.flatnonzero(is_fake == value)
        for i in np.random.default_rng(0).permutation(rows)[:PER_KIND]:
            yield (decode(table["image"].iloc[i]["bytes"]), value,
                   f"{name}_{'fake' if value else 'real'}", f"{name}_{i}")


def dff_images(folder):
    """The file name starts with the person's id, so one person stays in one split later."""
    path = f"datasets/OpenRL/DeepFakeFace/{folder}.zip"
    with zipfile.ZipFile(HfFileSystem().open(path, block_size=16 * 2**20)) as archive:
        for name in [n for n in archive.namelist() if n.endswith(".jpg")][:PER_KIND]:
            person = "dff_" + Path(name).name.split("_")[0]
            yield decode(archive.read(name)), int(folder != "wiki"), DFF_KINDS[folder], person


def images(source):
    if source.startswith("dff:"):
        return dff_images(source.split(":")[1])
    if source == "webcam":
        return webcam_images()
    return table_images(source)


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    for source in sys.argv[1:]:
        crops, info, missed = [], [], 0
        with load_detector() as face_detector:
            for image, fake, kind, person in images(source):
                ready = prepare(face_detector, image)
                if ready is None:
                    missed += 1
                    continue
                crops.append(ready)
                info.append((fake, kind, person))
        fake, kind, person = (np.array(column) for column in zip(*info))
        np.savez(FOLDER / f"{source.replace(':', '_')}.npz", crops=np.array(crops),
                 fake=fake.astype(int), kind=kind, person=person)
        print(f"{source}: {len(crops)} faces, {missed} without a face", flush=True)


if __name__ == "__main__":
    main()
