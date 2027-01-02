"""Week 3: download FaceForensics++ videos.

    python src/collect_videos.py            520 videos for tuning and testing (about 1 GB)
    python src/collect_videos.py --train    1470 other videos for training (about 2.8 GB)

No person appears in more than one group (train, tune, test, final, fresh).
Dataset and terms: https://github.com/ondyari/FaceForensics
"""
import argparse
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem

ARCHIVE = "datasets/bitmind/FaceForensicsC23/FaceForensics++_C23.zip"
FOLDER = Path(__file__).resolve().parent.parent / "data" / "videos"
METHODS = ["Deepfakes", "Face2Face", "FaceShifter", "FaceSwap", "NeuralTextures"]
PAIRS_PER_METHOD, TUNE_PAIRS = 10, 4
TRAIN_PAIRS = 210


def all_pairs(names):
    """The two people behind every fake, always in the same shuffled order."""
    pairs = sorted({tuple(sorted(Path(n).stem.split("_"))) for n in names if "/Deepfakes/" in n})
    random.Random(0).shuffle(pairs)
    return [pair for pair in pairs if len(pair) == 2]      # the zip also lists the folder itself


def place(side, kind, stem):
    inside = f"FaceForensics++_C23/{'real' if kind == 'real' else 'fake/' + kind}/{stem}.mp4"
    return inside, FOLDER / side / kind / f"{stem}.mp4"


def unused_pairs(names):
    used = {person for inside in choose(names) for person in Path(inside).stem.split("_")}
    return [pair for pair in all_pairs(names) if not used & set(pair)]


def choose_more(names):
    """80 more tuning videos, and a new test for every later round of training ("final", then "fresh").

    After looking at a test we improved the model, so only new people give a fair result.
    """
    chosen = {}
    for index, (a, b) in enumerate(unused_pairs(names)[TRAIN_PAIRS:TRAIN_PAIRS + 80]):
        side, method = "tune" if index < 20 else "final" if index < 50 else "fresh", METHODS[index % len(METHODS)]
        chosen.update([place(side, "real", a), place(side, "real", b),
                       place(side, method, f"{a}_{b}"), place(side, method, f"{b}_{a}")])
    return chosen


def choose_train(names):
    """Pairs of people who are not in the test set: both real videos and one fake per method."""
    chosen = {}
    for a, b in unused_pairs(names)[:TRAIN_PAIRS]:
        chosen.update([place("train", "real", a), place("train", "real", b)])
        for index, method in enumerate(METHODS):
            stem = f"{a}_{b}" if index % 2 else f"{b}_{a}"
            chosen.update([place("train", method, stem)])
    return chosen


def choose(names):
    """Pick videos. Returns {path in the zip: path on disk}.

    A fake called 012_026 mixes real videos 012 and 026. Both reals and both of their fakes
    go to the same side (tune or test), so no person is on both sides.
    """
    pairs, chosen, used = all_pairs(names), {}, set()
    for index, method in enumerate(METHODS * PAIRS_PER_METHOD):
        side = "tune" if index // len(METHODS) < TUNE_PAIRS else "test"
        a, b = next(p for p in pairs if not used & set(p))
        used |= {a, b}
        for kind, stem in (("real", a), ("real", b), (method, f"{a}_{b}"), (method, f"{b}_{a}")):
            chosen.update([place(side, kind, stem)])
    return chosen


def fetch(jobs):
    """Read some videos straight out of the 18 GB zip, without downloading all of it."""
    with HfFileSystem().open(ARCHIVE, "rb", block_size=2**20) as remote:
        archive = zipfile.ZipFile(remote)
        for inside, path in jobs:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_suffix(".part")          # a stopped download never looks finished
            part.write_bytes(archive.read(inside))
            part.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    with HfFileSystem().open(ARCHIVE, "rb") as remote:
        names = set(zipfile.ZipFile(remote).namelist())
    chosen = choose_train(names) if args.train else choose(names) | choose_more(names)
    assert set(chosen) <= names, set(chosen) - names
    missing = [job for job in chosen.items() if not job[1].exists()]
    print(f"{len(chosen)} videos chosen, {len(missing)} to download")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, [missing[i::6] for i in range(6)]))
    print("Done:", FOLDER)


if __name__ == "__main__":
    main()
