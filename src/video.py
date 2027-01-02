"""Week 3: short video -> sampled frames -> faces -> one Real/Fake answer for the whole video.

Run from the project root:
    python src/video.py data/samples/head-pose-face-detection-female.mp4
    python src/video.py my_video.mp4 --frames 32
"""
import argparse
import math

import cv2
import numpy as np

from detector import analyse_image, load_classifier, load_video_classifier, shrink
from face_pipeline import extract_frames, load_detector

FRAMES = 16              # frames looked at per video, spread evenly from start to end
VIDEO_MARGIN = 0.5       # videos are cut to 1.5 times the face box; photos use 2.4
MIN_FRAMES = 3           # with fewer usable frames we do not trust an answer


def frame_count(path):
    """Number of frames in a video. Some files do not store it, then we count them."""
    video = cv2.VideoCapture(str(path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 0
        while video.grab():
            total += 1
    video.release()
    return total


def sample_frames(path, count=FRAMES, same_as=None):
    """Up to `count` evenly spaced frames: [(seconds, BGR image), ...]. ValueError if it is not a video.

    same_as: take the same frame numbers as from this other video, even if the lengths differ."""
    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS) or 25
    video.release()
    every_seconds = math.ceil(frame_count(same_as or path) / count) / fps
    try:
        frames = extract_frames(path, every_seconds)
    except FileNotFoundError as error:
        raise ValueError("This file could not be opened as a video.") from error
    if not frames:
        raise ValueError("This video has no readable frames.")
    return [(number / fps, shrink(frame)) for number, frame in frames]


def video_verdict(scores, not_sure):
    """Combine one Fake score per frame into (label, average Fake score, reason)."""
    if len(scores) < MIN_FRAMES:
        return "Not sure", None, f"A clear face was found in only {len(scores)} frame(s)."
    fake = float(np.mean(scores))
    low, high = not_sure
    if low <= fake < high:
        return "Not sure", fake, "The average score is too close to call."
    return ("AI-Manipulated" if fake >= high else "Real"), fake, ""


def analyse_video(path, face_detector, classifier, count=FRAMES):
    """Sample frames from a video file and check them."""
    return analyse_frames(sample_frames(path, count), face_detector, classifier)


def analyse_frames(sampled, face_detector, classifier):
    """Check every sampled frame, then average over time."""
    frames = []
    for seconds, image in sampled:
        result = analyse_image(image, face_detector, classifier)
        # A video is fake if anyone in it is fake, so a frame's score is its most suspicious face.
        # shortcut: people are not tracked between frames, add tracking if crowd videos matter.
        usable = [face for face in result["faces"] if not face["too_small"]]
        worst = max(usable, key=lambda face: face["fake"], default=None)
        frames.append({"seconds": seconds, "boxed": result["boxed"], "face": worst,
                       "fake": worst["fake"] if worst else None})
    scores = [frame["fake"] for frame in frames if frame["fake"] is not None]
    label, fake, reason = video_verdict(scores, classifier.not_sure)
    return {"label": label, "fake": fake, "reason": reason, "frames": frames, "used": len(scores)}


def main():
    parser = argparse.ArgumentParser(description="Real or fake? Check short videos.")
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--frames", type=int, default=FRAMES, help="frames to look at per video")
    args = parser.parse_args()

    classifier = load_video_classifier(load_classifier())
    print(f"Model: {classifier.name} on {classifier.device}\n")
    with load_detector() as face_detector:
        for path in args.videos:
            try:
                result = analyse_video(path, face_detector, classifier, args.frames)
            except ValueError as error:
                print(f"{path}: {error}\n")
                continue
            score = "" if result["fake"] is None else f"Fake {result['fake']:.1%}"
            print(f"{path}: {result['label']}  {score}  {result['reason']}")
            print(f"  usable frames: {result['used']} of {len(result['frames'])}")
            for frame in result["frames"]:
                shown = "no clear face" if frame["fake"] is None else f"Fake {frame['fake']:.1%}"
                print(f"  {frame['seconds']:6.1f} s  {shown}")
            print()


if __name__ == "__main__":
    main()
