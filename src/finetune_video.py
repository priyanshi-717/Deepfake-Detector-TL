"""Week 3: train a separate model for videos: python src/finetune_video.py --name video

Starts from our photo model (models/final) and trains on FaceForensics++ frames. The photo model
is not changed. Run src/collect_videos.py (with and without --train),
src/compress_videos.py and src/collect_video_faces.py first.

What helps here:
  1. Pairs: every fake is shown next to the real frame it was made from, so the only
     difference between them is the manipulation, not the person, light or background.
  2. A tighter crop than for photos, so small traces around the mouth survive.
  3. Light picture damage only. Heavy blur would wipe out those same traces.
  4. 40% of the frames come from compressed copies of the videos. Both sides of a pair do.
The best step is chosen on the tuning videos and their compressed copies. No test video is opened here.
"""
import argparse
import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import ViTForImageClassification

from collect_video_faces import MARGIN, load_video_faces
from collect_videos import METHODS
from compare_models import not_sure_band
from finetune import ROOT, self_blend, to_tensor
from video import VIDEO_MARGIN

COMPRESSED = 0.4                                  # share of training pairs from compressed copies
KEEP = (1 + VIDEO_MARGIN) / (1 + MARGIN)          # the part of a saved face that the app will see


def decode(data):
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def cut(face, share, size, x=0.5, y=0.5):
    """Cut out a square `share` as wide as the picture (x, y = 0.5 is the middle) and resize it."""
    full = face.shape[0]
    side = round(full * share)
    left, top = round((full - side) * x), round((full - side) * y)
    return cv2.resize(face[top:top + side, left:left + side], (size, size), interpolation=cv2.INTER_AREA)


def vary(face, rng, size):
    """Small random changes, the same kinds for real and fake faces."""
    face = cut(face, rng.uniform(0.76, 1), size, rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8))
    if rng.random() < 0.5:
        face = face[:, ::-1]
    if rng.random() < 0.4:                                                         # light and colour
        face = np.clip(face * rng.uniform(0.8, 1.2) + rng.uniform(-12, 12, 3), 0, 255).astype(np.uint8)
    if rng.random() < 0.1:                                                         # low resolution
        small = int(size * rng.uniform(0.5, 0.9))
        face = cv2.resize(cv2.resize(face, (small, small), interpolation=cv2.INTER_AREA), (size, size))
    if rng.random() < 0.3:
        quality = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(60, 100))]
        face = decode(cv2.imencode(".jpg", face, quality)[1])
    return np.ascontiguousarray(face)


class Pairs:
    """Batches of real frames, each next to a fake version of the same frame."""

    def __init__(self, videos, size, blend):
        self.real = {v["video"]: v for v in videos if v["kind"] == "real"}
        # A fake called 012_026 is video 012 with a changed face
        self.fakes = {m: [v for v in videos if v["kind"] == m and v["video"].split("_")[0] in self.real] for m in METHODS}
        self.size, self.blend = size, blend

    def one(self, rng):
        if rng.random() < self.blend:                      # a home-made fake, see finetune.py
            video = list(self.real.values())[rng.integers(len(self.real))]
            real = decode(video["faces"][rng.choice(list(video["faces"]))])
            fake = self_blend(real, rng, zoom_in=2.4 / (1 + MARGIN))
        else:
            videos = self.fakes[rng.choice(METHODS)]
            video = videos[rng.integers(len(videos))]
            source = self.real[video["video"].split("_")[0]]
            both = sorted(set(video["faces"]) & set(source["faces"])) or None
            position = rng.choice(both or list(video["faces"]))
            fake = decode(video["faces"][position])
            real = decode(source["faces"][position if both else rng.choice(list(source["faces"]))])
        return vary(real, rng, self.size), vary(fake, rng, self.size)


class Batches:
    """Half real, half fake, mixing the original videos with their compressed copies."""

    def __init__(self, normal, compressed, batch, seed=0):
        self.normal, self.compressed, self.pairs = normal, compressed, batch // 2
        self.rng = np.random.default_rng(seed)

    def one(self, seed):
        rng = np.random.default_rng(seed)
        return (self.compressed if rng.random() < COMPRESSED else self.normal).one(rng)

    def make(self, pool):
        done = list(pool.map(self.one, self.rng.integers(0, 2**62, self.pairs)))
        return [real for real, _ in done] + [fake for _, fake in done]


def parameter_groups(model, rate, decay=0.75):
    """Early layers know general vision, so they change slowly. Later layers change faster."""
    layers = model.config.num_hidden_layers
    groups = {}
    for name, parameter in model.named_parameters():
        if "classifier" in name:
            speed = rate * 10
        elif "embeddings" in name:
            speed = rate * decay ** (layers + 1)
        elif ".layers." in name or ".layer." in name:
            number = int(name.split(".layers." if ".layers." in name else ".layer.")[1].split(".")[0])
            speed = rate * decay ** (layers - number)
        else:
            speed = rate
        groups.setdefault(speed, []).append(parameter)
    return [{"params": parameters, "lr": speed} for speed, parameters in groups.items()]


def video_scores(model, videos, size, device):
    """Average Fake score of every video."""
    faces = [cut(decode(face), KEEP, size) for video in videos for face in video["faces"].values()]
    scores = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        for start in range(0, len(faces), 64):
            logits = model(to_tensor(faces[start:start + 64], device), interpolate_pos_encoding=True).logits
            scores.append(logits[:, 0].float().sigmoid().cpu().numpy())
    ends = np.cumsum([len(video["faces"]) for video in videos])[:-1]
    return np.array([part.mean() for part in np.split(np.concatenate(scores), ends)])


def save_settings(folder, tune, truth, size, device):
    """Write what the app needs to know, including the Not sure limits (from the tuning videos)."""
    model = ViTForImageClassification.from_pretrained(folder).eval().to(device)
    scores = video_scores(model, tune, size, device)
    band = not_sure_band({"real": scores[~truth], "fake": scores[truth]}, {"real": 0, "fake": 1})
    settings = {"size": size, "margin": VIDEO_MARGIN, "not_sure": band, "tuning_auc": roc_auc_score(truth, scores)}
    (folder / "video.json").write_text(json.dumps(settings))
    print(settings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--rate", type=float, default=5e-5)
    parser.add_argument("--blend", type=float, default=0.15, help="share of home-made (self-blended) fakes")
    parser.add_argument("--start-from", default="final")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    cv2.setNumThreads(1)

    tune = load_video_faces("tune") + load_video_faces("tune_small")
    small = np.arange(len(tune)) >= len(tune) - len(load_video_faces("tune_small"))
    truth = np.array([video["kind"] != "real" for video in tune])
    normal, compressed = (Pairs(load_video_faces(side), args.size, args.blend) for side in ("train", "train_small"))
    pairs = Batches(normal, compressed, args.batch)
    for part in (normal, compressed):
        print({"real": len(part.real), **{m: len(v) for m, v in part.fakes.items()}, "tune": len(tune)}, flush=True)

    model = ViTForImageClassification.from_pretrained(ROOT / "models" / args.start_from).to(device)
    # A smoothed copy (moving average) of the weights is steadier than the weights themselves
    smooth = copy.deepcopy(model).eval()
    groups = parameter_groups(model, args.rate)
    optimiser = torch.optim.AdamW(groups, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [g["lr"] for g in groups], total_steps=args.steps, pct_start=0.1)
    target = torch.cat([torch.full((args.batch // 2,), 0.05), torch.full((args.batch // 2,), 0.95)]).to(device)
    folder, best, start = ROOT / "models" / args.name, 0, time.time()
    print(f"before training: tuning AUC {roc_auc_score(truth, video_scores(smooth, tune, args.size, device)):.3f}", flush=True)

    with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(1) as ahead:
        upcoming = ahead.submit(pairs.make, pool)
        for step in range(1, args.steps + 1):
            faces = upcoming.result()
            upcoming = ahead.submit(pairs.make, pool)
            model.train()
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(to_tensor(faces, device), interpolate_pos_encoding=True).logits[:, 0]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            with torch.no_grad():
                keep = min(0.995, step / (step + 10))
                for old, new in zip(smooth.parameters(), model.parameters()):
                    old.lerp_(new, 1 - keep)
            if step % 500 == 0 or step == args.steps:
                scores = video_scores(smooth, tune, args.size, device)
                auc, right = roc_auc_score(truth, scores), (scores >= 0.5) == truth
                print(f"step {step}  loss {loss.item():.3f}  tuning AUC {auc:.3f}  "
                      f"(normal {roc_auc_score(truth[~small], scores[~small]):.3f}, compressed "
                      f"{roc_auc_score(truth[small], scores[small]):.3f})  right {right.mean():.0%} "
                      f"(real {right[~truth].mean():.0%}, fake {right[truth].mean():.0%})  {time.time() - start:.0f}s", flush=True)
                if auc > best:
                    best = auc
                    smooth.save_pretrained(folder)
    save_settings(folder, tune, truth, args.size, device)


if __name__ == "__main__":
    main()
