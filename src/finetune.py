"""Week 3: fine-tune the CommunityForensics ViT on varied real and fake faces.

Run from the project root, after src/collect_faces.py:
    python src/finetune.py --name full
    python src/finetune.py --name strict --leave-out face_swap      # never sees a real face-swap tool
    python src/finetune.py --name final --start-from full --smallest 0.12 --steps 750 --rate 1.5e-5
                                                # continue from "full" with small, blurry faces

Two ideas make it work on faces it has not seen:
  1. Self-blended images (Shiohara and Yamasaki, CVPR 2022): change a real face a little and
     blend it back onto itself. This leaves the same blending edges as a face swap, so the
     model learns the traces of swapping instead of one particular tool.
  2. The same random blur, resizing, noise and JPEG damage on real and fake pictures, so
     picture quality cannot give the answer away.

LFW and the webcam video are never trained on. The best model is saved in models/<name>/.
"""
import argparse
import json
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import ViTForImageClassification

ROOT = Path(__file__).resolve().parent.parent
FACES = ROOT / "data" / "faces"
BASE_MODEL = "buildborderless/CommunityForensics-DeepfakeDet-ViT"
TEST_ONLY = ("lfw_real", "webcam_real")
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)


# ---------- 1. Data ----------

def split_of(person):
    """The same person always lands in the same split: 70% train, 10% validation, 20% test."""
    bucket = zlib.crc32(person.encode()) % 10
    return "test" if bucket < 2 else "val" if bucket == 2 else "train"


def load_faces():
    """{split: {kind: [crops]}} and {kind: is_fake}."""
    splits, is_fake = {"train": {}, "val": {}, "test": {}}, {}
    for file in sorted(FACES.glob("*.npz")):
        with np.load(file) as data:
            crops, fake, kinds, people = data["crops"], data["fake"], data["kind"], data["person"]
        for crop, f, kind, person in zip(crops, fake, kinds, people):
            kind = str(kind)
            is_fake[kind] = int(f)
            split = "test" if kind in TEST_ONLY else split_of(str(person))
            splits[split].setdefault(kind, []).append(crop)
    return splits, is_fake


def self_blend(face, rng):
    """Blend a slightly changed copy of a real face back onto itself: a fake with no fake tool."""
    size = face.shape[0]
    changed = face.astype(np.float32)
    changed = changed * rng.uniform(0.85, 1.15) + rng.uniform(-15, 15, 3)          # brightness and colour
    if rng.random() < 0.5:                                                         # softer, like a generated face
        small = int(size * rng.uniform(0.35, 0.8))
        changed = cv2.resize(cv2.resize(changed, (small, small), interpolation=cv2.INTER_AREA), (size, size))
    else:                                                                          # sharper
        changed += rng.uniform(0.2, 0.8) * (changed - cv2.GaussianBlur(changed, (0, 0), 2))
    zoom, middle = rng.uniform(0.96, 1.04), size / 2
    move = np.float32([[zoom, 0, (1 - zoom) * middle + rng.uniform(-4, 4)],
                       [0, zoom, (1 - zoom) * middle + rng.uniform(-4, 4)]])
    changed = cv2.warpAffine(changed, move, (size, size), borderMode=cv2.BORDER_REFLECT)

    # A wobbly oval over the face, with soft edges
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    radius = rng.uniform(0.85, 1.15, 14)
    wide, tall = size * rng.uniform(0.15, 0.24), size * rng.uniform(0.19, 0.30)
    points = np.stack([middle + wide * radius * np.cos(angles), middle + tall * radius * np.sin(angles)], 1)
    mask = np.zeros((size, size), np.float32)
    cv2.fillPoly(mask, [points.astype(np.int32)], 1.0)
    mask = cv2.GaussianBlur(mask, (0, 0), rng.uniform(1.5, 8)) * rng.choice([0.5, 0.75, 1, 1, 1])
    return np.clip(changed * mask[..., None] + face * (1 - mask[..., None]), 0, 255).astype(np.uint8)


def shrink(face, small, quality=None):
    """What a small, far-away face looks like after enlarging it, with optional video-like compression."""
    size = face.shape[0]
    face = cv2.resize(face, (small, small), interpolation=cv2.INTER_AREA)
    if quality:
        face = cv2.imdecode(cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    return cv2.resize(face, (size, size), interpolation=cv2.INTER_CUBIC)


def damage(face, rng, smallest=0.3):
    """Random everyday picture damage, applied to real and fake faces in the same way."""
    if rng.random() < 0.5:
        face = face[:, ::-1]
    size = face.shape[0]
    if rng.random() < 0.5:                                                         # slightly different framing
        side = int(size * rng.uniform(0.75, 1))
        top, left = rng.integers(0, size - side + 1, 2)
        face = cv2.resize(face[top:top + side, left:left + side], (size, size))
    if rng.random() < 0.5:                                                         # low resolution
        face = shrink(face, int(size * rng.uniform(smallest, 0.9)),
                      int(rng.integers(40, 100)) if rng.random() < 0.5 else None)
    if rng.random() < 0.2:
        face = cv2.GaussianBlur(face, (0, 0), rng.uniform(0.3, 1.5))
    if rng.random() < 0.2:
        face = np.clip(face + rng.normal(0, rng.uniform(1, 8), face.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        face = np.clip(face * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20), 0, 255).astype(np.uint8)
    if rng.random() < 0.7:
        quality = int(rng.integers(40, 100))
        face = cv2.imdecode(cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)
    return face


def to_tensor(faces_bgr, device):
    batch = torch.from_numpy(np.ascontiguousarray(np.stack(faces_bgr)[..., ::-1])).to(device)
    return (batch.permute(0, 3, 1, 2).float() / 255 - MEAN.to(device)) / STD.to(device)


class Batches:
    """Half real, half fake. Every kind is equally likely, so big datasets do not dominate."""

    def __init__(self, faces, is_fake, size, seed=0, smallest=0.3):
        self.faces, self.size, self.smallest = faces, size, smallest
        self.real = [k for k in faces if not is_fake[k]]
        self.fakes = [k for k in faces if is_fake[k]] + ["self_blend"] * 2
        self.rng = np.random.default_rng(seed)

    def one(self, job):
        fake, seed = job
        rng = np.random.default_rng(seed)
        kind = rng.choice(self.fakes if fake else self.real)
        blend = kind == "self_blend"
        pool = self.faces[rng.choice(self.real) if blend else kind]
        face = pool[rng.integers(len(pool))]
        return damage(self_blend(face, rng) if blend else face, rng, self.smallest)

    def make(self, pool):
        fake = np.arange(self.size) % 2
        return list(pool.map(self.one, zip(fake, self.rng.integers(0, 2**62, self.size)))), fake


# ---------- 2. Training and testing ----------

def predict(model, faces, device, batch=128):
    scores = []
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        for start in range(0, len(faces), batch):
            logits = model(to_tensor(faces[start:start + batch], device), interpolate_pos_encoding=True).logits
            scores.append(logits[:, 0].float().sigmoid().cpu().numpy())
    return np.concatenate(scores)


def summarise(scores, is_fake):
    """scores: {kind: fake probabilities}. Every kind counts equally."""
    right = {k: float(np.mean((s >= 0.5) == is_fake[k])) for k, s in scores.items()}
    real = np.mean([v for k, v in right.items() if not is_fake[k]])
    fake = np.mean([v for k, v in right.items() if is_fake[k]])
    truth = np.concatenate([np.full(len(s), is_fake[k]) for k, s in scores.items()])
    return {"balanced": float((real + fake) / 2), "real": float(real), "fake": float(fake),
            "auc": float(roc_auc_score(truth, np.concatenate(list(scores.values())))), "kinds": right}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--leave-out", nargs="*", default=[], help="kinds never used in training")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--rate", type=float, default=3e-5, help="learning rate; the last layer uses 10 times this")
    parser.add_argument("--start-from", help="continue from models/<this name> instead of the original model")
    parser.add_argument("--smallest", type=float, default=0.3, help="0.12 = as blurry as a 31 pixel crop")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    cv2.setNumThreads(1)                                  # we already use one thread per picture

    splits, is_fake = load_faces()
    for split in ("train", "val"):
        for kind in args.leave_out:
            splits[split].pop(kind, None)
    print({s: {k: len(v) for k, v in kinds.items()} for s, kinds in splits.items()}, flush=True)

    model = ViTForImageClassification.from_pretrained(
        ROOT / "models" / args.start_from if args.start_from else BASE_MODEL).to(device)
    head = list(model.classifier.parameters())
    optimiser = torch.optim.AdamW([{"params": model.vit.parameters(), "lr": args.rate},
                                   {"params": head, "lr": args.rate * 10}], weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, [args.rate, args.rate * 10], total_steps=args.steps, pct_start=0.1)
    batches = Batches(splits["train"], is_fake, args.batch, smallest=args.smallest)
    folder, best, start = ROOT / "models" / args.name, 0, time.time()
    # Validation also has a small-face copy, about as blurry as people far from the camera
    small_val = {k: [shrink(f, 80, 75) for f in v] for k, v in splits["val"].items()}

    with ThreadPoolExecutor(8) as pool, ThreadPoolExecutor(1) as ahead:
        upcoming = ahead.submit(batches.make, pool)       # prepare the next batch while the GPU works
        for step in range(1, args.steps + 1):
            faces, fake = upcoming.result()
            upcoming = ahead.submit(batches.make, pool)
            model.train()
            with torch.autocast(device, dtype=torch.bfloat16):
                logits = model(to_tensor(faces, device), interpolate_pos_encoding=True).logits[:, 0]
            target = torch.tensor(fake, dtype=torch.float32, device=device) * 0.9 + 0.05     # softer targets
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target)
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            if step % 250 == 0 or step == args.steps:
                model.eval()
                val = summarise({k: predict(model, v, device) for k, v in splits["val"].items()}, is_fake)
                small = summarise({k: predict(model, v, device) for k, v in small_val.items()}, is_fake)
                score = (val["balanced"] + small["balanced"]) / 2
                print(f"step {step}  loss {loss.item():.3f}  validation balanced {val['balanced']:.1%}  "
                      f"small faces {small['balanced']:.1%} (real {small['real']:.0%}, fake {small['fake']:.0%})  "
                      f"{time.time() - start:.0f}s", flush=True)
                if score > best:                # keep the best on validation, never on test
                    best = score
                    model.save_pretrained(folder)

    model = ViTForImageClassification.from_pretrained(folder).eval().to(device)
    test = summarise({k: predict(model, v, device) for k, v in splits["test"].items()}, is_fake)
    test["left_out"] = args.leave_out
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"week3_{args.name}.json").write_text(json.dumps(test, indent=2))
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
