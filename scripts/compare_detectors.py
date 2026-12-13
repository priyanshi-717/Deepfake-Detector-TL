import src.envsetup  # noqa: F401  (must be first)
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.sanity_check_models import load_labeled
from src.config import MODEL_MARGIN, MediaLimits
from src.eval.metrics import auc_ci
from src.models.effnet import EfficientNetB0FFPP
from src.pipeline.aggregate import agg_median
from src.pipeline.errors import MediaError
from src.pipeline.extract import extract_media
from src.pipeline.faces import MediaPipeFaceDetector, YuNetFaceDetector
from src.pipeline.media import sample_video
from src.pipeline.profiling import StageTimer
from src.pipeline.tracking import _iou


def box_width_ratio(items, blaze, yunet, lim) -> float:
    """Median YuNet/BlazeFace width over frames where both find the same (IoU>0.5) largest face."""
    ratios = []
    for p, _ in items:
        try:
            raw = sample_video(p, lim, StageTimer(), {})
        except MediaError:
            continue
        for _, _, bgr in raw:
            a, b = blaze.detect(bgr), yunet.detect(bgr)
            if a and b and _iou(a[0].box, b[0].box) > 0.5:
                ratios.append((b[0].box[2] - b[0].box[0]) / (a[0].box[2] - a[0].box[0]))
    return float(np.median(ratios)) if ratios else 1.0


def run(det, margin, items, model, base):
    lim, out, t_det, n_det = replace(base, margin=margin), {}, 0.0, 0
    for p, y in items:
        r = extract_media(p, det, lim)
        s = r.timer.samples.get("detect", [])
        t_det, n_det = t_det + sum(s), n_det + len(s)
        if r.status.value == "ok":
            out[p.name] = (y, agg_median(model.predict_fake_prob(r.crops)), r.primary_coverage)
    return out, t_det / max(n_det, 1)


def auc_str(res, keys):
    auc, lo, hi = auc_ci([res[k][0] for k in keys], [res[k][1] for k in keys])
    return f"{auc:.2f} [{lo:.2f}, {hi:.2f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("samples/labeled"))
    a = ap.parse_args()

    items, base, m0 = load_labeled(a.root), MediaLimits(), MODEL_MARGIN["effnet_b0_ffpp"]
    blaze, yunet, model = MediaPipeFaceDetector(base), YuNetFaceDetector(base), EfficientNetB0FFPP()

    r = box_width_ratio(items, blaze, yunet, base)
    m_eq = max(0.0, ((1 + 2 * m0) / r - 1) / 2)
    print(f"YuNet/BlazeFace box-width ratio {r:.2f} -> equivalent margin {m_eq:.3f} (BlazeFace uses {m0})\n")

    cfgs = [("blazeface", blaze, m0), ("yunet_same_margin", yunet, m0), ("yunet_equiv_margin", yunet, m_eq)]
    res = {n: run(d, m, items, model, base) for n, d, m in cfgs}

    shared = sorted(set(res["blazeface"][0]) & set(res["yunet_equiv_margin"][0]))
    print(f"{'config':<20}{'usable':>7}{'det ms/fr':>11}{'coverage':>10}{'AUC (all usable)':>24}{'AUC (shared)':>24}")
    for n, _, _ in cfgs:
        d, ms = res[n]
        cov = np.mean([v[2] for v in d.values()]) if d else 0
        print(f"{n:<20}{len(d):>7}{ms:>11.1f}{cov:>10.0%}{auc_str(d, list(d)):>24}{auc_str(d, shared):>24}")
    print(f"\nshared clips: {len(shared)} of {len(items)}")

    b, y = res["blazeface"][0], res["yunet_equiv_margin"][0]
    for title, keys in (("rescued by YuNet", set(y) - set(b)), ("lost vs BlazeFace", set(b) - set(y))):
        print(f"{title}: {len(keys)}")
        for k in sorted(keys):
            lab, sc, _ = (y if title.startswith("rescued") else b)[k]
            print(f"  {'fake' if lab else 'real'}  score {sc:.2f}  {k[:70]}")


if __name__ == "__main__":
    main()