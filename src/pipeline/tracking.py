from dataclasses import dataclass
from math import hypot

import numpy as np


@dataclass
class Detection:
    frame_idx: int
    t_s: float
    box: tuple              # (x0, y0, x1, y1)
    score: float
    crop: np.ndarray        # RGB uint8
    track_id: int = -1


@dataclass
class TrackSummary:
    id: int
    n_frames: int
    mean_area: float
    t_start: float
    t_end: float


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _affinity(a, b) -> float:
    """max(IoU, 1 - normalised centre distance); 0 if sizes differ by more than 2x."""
    sa, sb = max(a[2] - a[0], a[3] - a[1]), max(b[2] - b[0], b[3] - b[1])
    if max(sa, sb) > 2.0 * min(sa, sb):
        return 0.0
    d = hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) / max(sa, sb)
    return max(_iou(a, b), 1.0 - d)


def link_tracks(per_frame: list, min_affinity: float = 0.25, max_gap: int = 3,
                solo_affinity: float = 0.10) -> list:
    """Greedy association over time-ordered per-frame detection lists. Deterministic."""
    tracks, last_seen = [], []
    for fi, dets in enumerate(per_frame):
        active = [ti for ti in range(len(tracks)) if fi - last_seen[ti] <= max_gap]
        solo = len(dets) == 1 and len(active) == 1       # no competing identity: be lenient
        thr = solo_affinity if solo else min_affinity
        cand = [(ti, di, _affinity(tracks[ti][-1].box, d.box))
                for ti in active for di, d in enumerate(dets)]
        cand.sort(key=lambda c: -c[2])
        used_t, used_d = set(), set()
        for ti, di, aff in cand:
            if aff < thr:
                break
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tracks[ti].append(dets[di])
            last_seen[ti] = fi
        for di, d in enumerate(dets):
            if di not in used_d:
                tracks.append([d])
                last_seen.append(fi)
    for tid, tr in enumerate(tracks):
        for d in tr:
            d.track_id = tid
    return tracks


def _mean_area(tr) -> float:
    return float(np.mean([(d.box[2] - d.box[0]) * (d.box[3] - d.box[1]) for d in tr]))


def select_primary(tracks: list):
    """Most persistent track; ties broken by larger mean face area."""
    if not tracks:
        return None
    return max(range(len(tracks)), key=lambda i: (len(tracks[i]), _mean_area(tracks[i])))


def pick_uniform(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    idx = np.unique(np.linspace(0, len(items) - 1, k).round().astype(int))
    return [items[i] for i in idx]


def summarize(tracks: list) -> list:
    return [TrackSummary(i, len(t), _mean_area(t), t[0].t_s, t[-1].t_s) for i, t in enumerate(tracks)]