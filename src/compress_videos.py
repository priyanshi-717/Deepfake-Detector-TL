"""Week 3: make compressed copies, like a video forwarded in a chat app: python src/compress_videos.py

Only the first 10 seconds are kept. Real videos saved again with strong compression looked fake to our first video model. So the model
also trains on compressed copies. A fake and the real video it was made from always get the same
settings, so compression can never give the answer away. Needs ffmpeg (https://ffmpeg.org).

data/videos/train/... -> data/videos/train_small/..., and the same for tune and every test.
"""
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor

from collect_videos import FOLDER


def compress(path):
    side, kind = path.parts[-3:-1]
    out = FOLDER / f"{side}_small" / kind / path.name
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    # The background person's name decides the strength: 28 = light, 36 = strong
    source = path.stem if side.startswith("celeb") else path.stem.split("_")[0]
    strength = 28 + zlib.crc32(source.encode()) % 9
    part = out.with_suffix(".part")          # a stopped copy never looks finished
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "2", "-i", str(path), "-an", "-t", "10",
                    "-vf", "scale=-2:'min(480,ih)'", "-c:v", "libx264", "-preset", "veryfast",
                    "-crf", str(strength), "-f", "mp4", str(part)], check=True)
    part.replace(out)


def main():
    paths = [p for side in ("train", "tune", "final", "fresh", "celeb", "celeb_fresh") for p in sorted((FOLDER / side).glob("*/*.mp4"))]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(compress, paths))
    print(f"{len(paths)} compressed copies")


if __name__ == "__main__":
    main()
