"""Week 3: cut faces out of the training videos: python src/collect_video_faces.py

Reads data/videos/<side>/<kind>/*.mp4 for the sides "train" and "tune" and their compressed copies
(from src/collect_videos.py and src/compress_videos.py).
To redo only one side: python src/collect_video_faces.py train
Every finished video is saved at once, so after an interruption just run it again.
The test videos are never opened here. Output: data/video_faces/<side>.npz

Videos get a tighter crop than photos (1.7 times the face box here, cut to about 1.5 later).
The photo crop of 2.4 squeezes the face so much that small traces around the mouth are lost.
Faces are kept as high-quality JPEG bytes, not pixels, so that they all fit in memory.
"""
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import local

import cv2
import numpy as np

from collect_videos import FOLDER
from detector import MIN_FACE
from face_pipeline import ROOT, crop_face, detect_faces, load_detector
from video import FRAMES, sample_frames

FACES = ROOT / "data" / "video_faces"
SIZE, MARGIN, JPEG_QUALITY = 384, 0.7, 95
TRAIN_FRAMES = 24
mine = local()                                    # each worker needs its own face detector


def faces_of(path, count):
    """[(frame position, JPEG bytes of its largest face), ...]"""
    if not hasattr(mine, "detector"):
        mine.detector = load_detector()
    # A fake can be shorter than its real video. Both must give the same moments, to compare them in training.
    source = path.parent.parent / "real" / f"{path.stem.split('_')[0]}.mp4"
    same_as = source if path.parts[-3].startswith("train") else None
    crops = []
    for position, (_, frame) in enumerate(sample_frames(path, count, same_as)):
        boxes = [box for box in detect_faces(mine.detector, frame) if max(box[2], box[3]) >= MIN_FACE]
        if boxes:
            crop = crop_face(frame, max(boxes, key=lambda b: b[2] * b[3]), size=SIZE, margin=MARGIN)
            crops.append((position, cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]))
    return crops


def faces_of_saved(path, count):
    """faces_of, but a video that was finished before an interruption is read back from disk."""
    done = FACES / "unfinished" / path.parts[-3] / f"{path.parent.name}_{path.stem}.npz"
    if not done.exists():
        crops = faces_of(path, count)
        done.parent.mkdir(parents=True, exist_ok=True)
        part = done.with_suffix(".part")
        with open(part, "wb") as file:
            np.savez(file, **{str(position): face for position, face in crops})
        part.replace(done)
    with np.load(done) as saved:
        return [(int(position), saved[position]) for position in saved.files]


def load_video_faces(side):
    """[{"kind", "video", "faces": {frame position: JPEG bytes}}, ...], one entry per video."""
    videos = {}
    with np.load(FACES / f"{side}.npz") as data:
        faces = np.split(data["bytes"], np.cumsum(data["length"])[:-1])
        for kind, video, position, face in zip(data["kind"], data["video"], data["position"], faces):
            entry = videos.setdefault((str(kind), str(video)), {"kind": str(kind), "video": str(video), "faces": {}})
            entry["faces"][int(position)] = face
    return list(videos.values())


def main():
    FACES.mkdir(parents=True, exist_ok=True)
    for side in sys.argv[1:] or ("tune", "tune_small", "train_small", "train"):
        paths = sorted((FOLDER / side).glob("*/*.mp4"))
        count = FRAMES if side.startswith("tune") else TRAIN_FRAMES
        faces, positions, kinds, names = [], [], [], []
        with ThreadPoolExecutor(6) as pool:
            for path, crops in zip(paths, pool.map(lambda path: faces_of_saved(path, count), paths)):
                faces += [face for _, face in crops]
                positions += [position for position, _ in crops]
                kinds += [path.parent.name] * len(crops)
                names += [path.stem] * len(crops)
        np.savez(FACES / f"{side}.npz", bytes=np.concatenate(faces), length=[len(f) for f in faces],
                 kind=kinds, video=names, position=positions)
        shutil.rmtree(FACES / "unfinished" / side)
        print(f"{side}: {len(paths)} videos, {len(faces)} faces", flush=True)


if __name__ == "__main__":
    main()
