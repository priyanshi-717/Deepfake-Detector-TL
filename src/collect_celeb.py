"""Week 3: download 240 Celeb-DF v2 videos (about 400 MB): python src/collect_celeb.py

A second dataset the model never trains on. It shows whether the model learned to spot fakes
in general or only FaceForensics++. Two groups of 120: "celeb" helped us choose between models,
so "celeb_fresh" is kept for the last test. Each group has 60 real (30 celebrity interviews, 30 YouTube) and 60 face swaps, all from the official test list.
Dataset and terms: https://github.com/yuezunli/celeb-deepfakeforensics
"""
import random
import shutil
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download

from collect_videos import FOLDER

REPO = "gonnerthetooner/deepfake_video_data"
COUNTS = {"Celeb-real": 30, "YouTube-real": 30, "Celeb-synthesis": 60}


def main():
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    list_file = next(f for f in files if f.endswith("List_of_testing_videos.txt"))
    folder = list_file.rsplit("/", 1)[0]
    lines = open(hf_hub_download(REPO, list_file, repo_type="dataset")).read().split("\n")
    listed = dict(reversed(line.split()) for line in lines if line.strip())       # {video: "1" real or "0" fake}

    jobs = []
    for source, count in COUNTS.items():
        names = sorted(name for name in listed if name.startswith(source + "/"))
        kind = "Celeb-DF" if source == "Celeb-synthesis" else "real"
        assert {listed[n] for n in names} == {"0" if kind == "Celeb-DF" else "1"}, "labels do not match the folders"
        first = random.Random(0).sample(names, count)
        second = random.Random(1).sample(sorted(set(names) - set(first)), count)
        for side, chosen in (("celeb", first), ("celeb_fresh", second)):
            jobs += [(f"{folder}/{name}", FOLDER / side / kind / f"{source}_{name.split('/')[1]}") for name in chosen]

    def fetch(job):
        remote, path = job
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(hf_hub_download(REPO, remote, repo_type="dataset"), path.with_suffix(".part"))
            path.with_suffix(".part").replace(path)          # a stopped copy never looks finished

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, jobs))
    print(f"{len(jobs)} videos in {FOLDER}")


if __name__ == "__main__":
    main()
