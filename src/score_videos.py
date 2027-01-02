"""Week 3: Fake score of every sampled frame, for every model: python src/score_videos.py

Uses exactly the same code as the app. Saves results/week3_video_scores.json.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from threading import local

from collect_videos import FOLDER
from detector import DeepfakeClassifier, VideoClassifier, load_classifier
from face_pipeline import ROOT, load_detector
from video import analyse_frames, sample_frames

SCORES = ROOT / "results" / "week3_video_scores.json"
WORKERS = 6
SIDES = ("tune", "fresh", "fresh_small", "celeb_fresh", "celeb_fresh_small")
mine = local()                                    # each worker needs its own face detector


def score(path, models):
    """One table row: the video's label and every frame's Fake score from each model."""
    if not hasattr(mine, "detector"):
        mine.detector = load_detector()
    sampled = sample_frames(path)
    row = {"split": path.parts[-3], "kind": path.parts[-2], "video": path.stem}
    for name, classifier in models.items():
        frames = analyse_frames(sampled, mine.detector, classifier)["frames"]
        row[name] = [None if f["fake"] is None else round(f["fake"], 4) for f in frames]
    return row


def main():
    paths = sorted(p for side in SIDES for p in FOLDER.glob(f"{side}/*/*.mp4"))
    assert paths, "No videos. Run src/collect_videos.py and src/collect_celeb.py"
    models = {"dima806": DeepfakeClassifier(), "fine_tuned": load_classifier(), "video_model": VideoClassifier()}
    rows = []
    with ThreadPoolExecutor(WORKERS) as pool:
        for row in pool.map(lambda path: score(path, models), paths):
            rows.append(row)
            if len(rows) % 20 == 0:
                print(f"{len(rows)} of {len(paths)} videos", flush=True)
    SCORES.write_text("[\n" + ",\n".join(json.dumps(row) for row in rows) + "\n]\n")


if __name__ == "__main__":
    main()
