import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODEL_MARGIN, MediaLimits
from src.models.effnet import EfficientNetB0FFPP
from src.models.vit_hf import ViTDeepfake
from src.pipeline.aggregate import AGGREGATORS, timeline
from src.pipeline.extract import extract_media
from src.pipeline.faces import MediaPipeFaceDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--model", choices=["effnet", "vit"], default="effnet")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--out", type=Path, default=Path("outputs/timeline.png"))
    a = ap.parse_args()

    model = EfficientNetB0FFPP() if a.model == "effnet" else ViTDeepfake()
    base = MediaLimits()
    lim = replace(base, margin=MODEL_MARGIN.get(model.name, base.margin))
    r = extract_media(a.path, MediaPipeFaceDetector(lim), lim)
    if r.status.value != "ok":
        raise SystemExit(f"{r.status.value}: {r.message}")
    fr = [f for f in r.frames if f.crop is not None]
    p = model.predict_fake_prob([f.crop for f in fr])
    tl = timeline([f.t_s for f in fr], p, a.thr)

    print(f"{a.path.name} [{model.name}, margin {lim.margin}] {len(fr)} frames")
    for name, fn in AGGREGATORS.items():
        print(f"  {name:<14}{fn(p):.3f}")

    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(tl["t_s"], tl["p_fake"], "o", ms=4, alpha=0.5, label="frame score")
    ax.plot(tl["t_s"], tl["smoothed"], "-", lw=2, label="median-filtered")
    ax.axhline(a.thr, ls="--", c="gray", lw=1)
    for t, flag in zip(tl["t_s"], tl["flagged"]):
        if flag:
            ax.axvspan(t - 0.3, t + 0.3, color="red", alpha=0.12, lw=0)
    ax.set(ylim=(-0.02, 1.02), xlabel="time (s)", ylabel="P(fake)", title=f"{a.path.name}  [{model.name}]")
    ax.legend(loc="upper right", fontsize=8)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()