import time
from pathlib import Path

import cv2
import numpy as np

from ..config import IMAGE_EXT, VIDEO_EXT, MediaLimits
from .errors import MediaError, Status
from .profiling import StageTimer


def check_file(path: Path, lim: MediaLimits) -> str:
    """Return 'image' or 'video'; raise MediaError otherwise."""
    if not path.is_file():
        raise MediaError(Status.CORRUPT, f"File not found: {path.name}")
    ext = path.suffix.lower()
    if ext not in IMAGE_EXT | VIDEO_EXT:
        raise MediaError(Status.UNSUPPORTED, f"Unsupported file type '{ext}'.")
    size_mb = path.stat().st_size / 2**20
    if size_mb == 0:
        raise MediaError(Status.CORRUPT, "File is empty.")
    if size_mb > lim.max_file_mb:
        raise MediaError(Status.TOO_LARGE, f"File is {size_mb:.0f} MB (limit {lim.max_file_mb:.0f} MB).")
    return "image" if ext in IMAGE_EXT else "video"


def check_resolution(h: int, w: int, lim: MediaLimits):
    if h <= 0 or w <= 0:
        raise MediaError(Status.CORRUPT, "Media reports zero dimensions.")
    if min(h, w) < lim.min_side_px:
        raise MediaError(Status.TOO_SMALL, f"Resolution {w}x{h} is below the {lim.min_side_px}px minimum.")
    if max(h, w) > lim.max_side_px:
        raise MediaError(Status.TOO_LARGE, f"Resolution {w}x{h} exceeds the {lim.max_side_px}px cap.")


def downscale(frame: np.ndarray, work_side: int) -> np.ndarray:
    h, w = frame.shape[:2]
    s = work_side / max(h, w)
    if s >= 1:
        return frame
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def read_image(path: Path, lim: MediaLimits) -> np.ndarray:
    # np.fromfile + imdecode: cv2.imread fails on non-ASCII Windows paths.
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if img is None:
        raise MediaError(Status.CORRUPT, "Image could not be decoded.")
    check_resolution(*img.shape[:2], lim)
    return downscale(img, lim.work_side_px)


def _count_frames(cap) -> int:
    n = 0
    while cap.grab():
        n += 1
    return n


def sample_video(path: Path, lim: MediaLimits, timer: StageTimer, meta: dict):
    """Uniformly sample frames. Returns [(frame_idx, t_seconds, bgr), ...]."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise MediaError(Status.CORRUPT, "Video could not be opened.")
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        check_resolution(h, w, lim)

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not (1.0 <= fps <= 240.0):              # also catches NaN
            fps, meta["fps_assumed"] = 30.0, True
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n <= 0:                                 # some containers lack a frame count
            with timer.stage("count_frames"):
                n = _count_frames(cap)
            cap.release()
            cap = cv2.VideoCapture(str(path))
        if n <= 0:
            raise MediaError(Status.CORRUPT, "Video contains no readable frames.")

        duration = n / fps
        meta.update(width=w, height=h, fps=round(fps, 2), n_frames=n, duration_s=round(duration, 2))
        if duration > lim.max_duration_s:
            raise MediaError(Status.TOO_LONG, f"Video is {duration:.0f}s (limit {lim.max_duration_s:.0f}s).")

        targets = np.unique(np.linspace(0, n - 1, min(lim.detect_frames, n)).round().astype(int))
        want, last = set(targets.tolist()), int(targets[-1])

        out, idx, t_decode = [], 0, 0.0
        while idx <= last:                          # sequential grab: deterministic, no inexact seeks
            t0 = time.perf_counter()
            ok = cap.grab()
            frame = None
            if ok and idx in want:
                ok, frame = cap.retrieve()
            t_decode += (time.perf_counter() - t0) * 1e3
            if not ok:
                break                               # frame-count metadata overestimated; keep what we have
            if frame is not None:
                with timer.stage("resize"):
                    frame = downscale(frame, lim.work_side_px)
                out.append((idx, idx / fps, frame))
            idx += 1
        timer.add("decode", t_decode)

        if not out:
            raise MediaError(Status.CORRUPT, "Could not decode any frames.")
        return out
    finally:
        cap.release()