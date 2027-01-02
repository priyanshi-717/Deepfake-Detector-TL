"""Week 3: check the face files and pack all that Colab needs into one zip: python src/pack_for_colab.py

Run src/collect_video_faces.py first. Output: outputs/deepfake_colab.zip, used by
notebooks/week3_colab_training.ipynb. Keep the zip private: it holds faces from a research dataset.
"""
import zipfile

import numpy as np

from collect_video_faces import FACES
from collect_videos import FOLDER
from face_pipeline import ROOT

SIDES = ("train", "train_small", "tune", "tune_small")


def main():
    people = {}
    for side in SIDES:
        with np.load(FACES / f"{side}.npz") as data:
            videos = set(zip(data["kind"], data["video"]))
            assert data["length"].sum() == len(data["bytes"]), f"{side}.npz is damaged"
        expected = len(list((FOLDER / side).glob("*/*.mp4")))
        print(f"{side}: faces from {len(videos)} of {expected} videos", flush=True)
        # A few videos may have no clear face, but an old or half-made file misses many
        assert len(videos) >= 0.99 * expected, f"{side}.npz is old. Run: python src/collect_video_faces.py {side}"
        people[side] = {person for _, video in videos for person in str(video).split("_")}
    assert not people["train"] & people["tune"], "The same person is in training and tuning"

    out = ROOT / "outputs" / "deepfake_colab.zip"
    part = out.with_suffix(".part")
    files = [*sorted((ROOT / "src").glob("*.py")), *sorted((ROOT / "models" / "final").iterdir()),
             *(FACES / f"{side}.npz" for side in SIDES)]
    with zipfile.ZipFile(part, "w") as pack:
        for path in files:
            pack.write(path, path.relative_to(ROOT).as_posix())
    part.replace(out)
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
