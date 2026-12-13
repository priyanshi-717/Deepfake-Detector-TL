from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from ..config import MediaLimits, margin_for
from .errors import MediaError, Status
from .faces import crop_face
from .media import check_file, read_image, sample_video
from .profiling import StageTimer
from .tracking import Detection, link_tracks, pick_uniform, select_primary, summarize


@dataclass
class FrameRecord:
    index: int
    t_s: float
    n_faces: int
    track_id: int | None = None
    box: tuple | None = None
    score: float | None = None
    crop: np.ndarray | None = None


@dataclass
class ExtractionResult:
    status: Status = Status.OK
    message: str = ""
    kind: str | None = None
    frames: list = field(default_factory=list)
    tracks: list = field(default_factory=list)
    primary_track: int | None = None
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    timer: StageTimer = field(default_factory=StageTimer)

    @property
    def crops(self) -> list:
        return [f.crop for f in self.frames if f.crop is not None]

    @property
    def face_rate(self) -> float:
        return sum(f.n_faces > 0 for f in self.frames) / len(self.frames) if self.frames else 0.0

    @property
    def primary_coverage(self) -> float:
        return sum(f.track_id is not None for f in self.frames) / len(self.frames) if self.frames else 0.0

    @property
    def multi_face_ratio(self) -> float:
        with_face = [f for f in self.frames if f.n_faces >= 1]
        return sum(f.n_faces > 1 for f in with_face) / len(with_face) if with_face else 0.0


def extract_media(path, detector, lim: MediaLimits = MediaLimits(), frame_fn=None) -> ExtractionResult:
    path, res = Path(path), ExtractionResult()
    timer = res.timer
    try:
        with timer.stage("validate"):
            res.kind = check_file(path, lim)
        if res.kind == "image":
            with timer.stage("decode"):
                raw = [(0, 0.0, read_image(path, lim))]
        else:
            raw = sample_video(path, lim, timer, res.meta)

        per_frame = []
        for idx, t, bgr in raw:
            if frame_fn is not None:
                bgr = frame_fn(bgr, idx)                  # degradation hook (stress tests only)
            with timer.stage("detect"):
                faces = detector.detect(bgr)
            with timer.stage("crop"):
                per_frame.append([
                    Detection(idx, t, f.box, f.score, cv2.cvtColor(
                        crop_face(bgr, f.box, lim.margin, lim.crop_size, lim.y_shift), cv2.COLOR_BGR2RGB))
                    for f in faces])

        with timer.stage("track"):
            tracks = link_tracks(per_frame, lim.track_min_affinity, lim.track_max_gap, lim.track_solo_affinity)
            p = select_primary(tracks)
        res.tracks, res.primary_track = summarize(tracks), p
        primary = tracks[p] if p is not None else []

        need = 1 if res.kind == "image" else min(lim.min_face_frames, len(raw))
        if len(primary) < need:
            raise MediaError(Status.NO_FACE, f"Primary face track covers {len(primary)}/{len(raw)} "
                                             f"sampled frames (need {need}).")

        by_frame = {d.frame_idx: d for d in primary}
        chosen = {d.frame_idx for d in pick_uniform(primary, lim.num_frames)}
        for (idx, t, _), dets in zip(raw, per_frame):
            d = by_frame.get(idx)
            res.frames.append(FrameRecord(
                idx, t, len(dets), p if d else None, d.box if d else None,
                d.score if d else None, d.crop if idx in chosen else None))

        if res.kind == "video" and len(primary) < len(raw):
            res.warnings.append(f"Primary face present in {len(primary)}/{len(raw)} sampled frames.")
        if res.multi_face_ratio > 0:
            res.warnings.append(f"Multiple faces in {res.multi_face_ratio:.0%} of frames; "
                                f"{len(tracks)} face tracks, analysing track {p}.")
    except MediaError as e:
        res.status, res.message = e.status, e.message
    except (cv2.error, OSError) as e:
        res.status, res.message = Status.CORRUPT, f"Decode failure: {type(e).__name__}"
    return res


def extract_with_fallback(path, primary, fallback, lim: MediaLimits = MediaLimits(), frame_fn=None) -> ExtractionResult:
    """Cheap detector first; re-run with the slower, higher-recall detector only if no usable face track.
    lim.margin is expressed in primary-detector (BlazeFace) box convention."""
    def go(det):
        return extract_media(path, det, replace(lim, margin=margin_for(det.name, lim.margin)), frame_fn)

    res = go(primary)
    res.meta["detector"] = primary.name
    if res.status is Status.NO_FACE and fallback is not None:
        res = go(fallback)
        res.meta["detector"] = f"{fallback.name} (fallback)"
    return res