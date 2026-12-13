from dataclasses import dataclass
from .envsetup import ROOT

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
MODEL_DIR = ROOT / "models_cache"
MODEL_MARGIN = {"effnet_b0_ffpp": 0.05}     # tuned on FF++ dev clips; others fall back to MediaLimits.margin

@dataclass(frozen=True)
class MediaLimits:
    max_file_mb: float = 100.0
    max_duration_s: float = 60.0    # hard reject above
    max_side_px: int = 7680         # hard reject above (8K)
    min_side_px: int = 64           # hard reject below
    work_side_px: int = 1280        # downscale larger frames before detection
    num_frames: int = 16            # uniformly sampled frames per video
    min_face_frames: int = 3        # videos need a face in at least this many frames
    min_det_conf: float = 0.6
    min_face_px: int = 48           # ignore tiny faces (junk crops)
    margin: float = 0.25            # crop side = face_side * (1 + 2*margin)
    crop_size: int = 224
    detect_frames: int = 48         # frames sampled for detection + tracking
    y_shift: float = 0.08           # move crop window up by this fraction of face size
    track_min_affinity: float = 0.25
    track_max_gap: int = 3          # sampled frames a track may go unseen
    track_solo_affinity: float = 0.10   # looser link when no competing identity exists
YUNET_BOX_RATIO = 0.90


def margin_for(detector: str, blaze_margin: float) -> float:
    if detector == "blazeface":
        return blaze_margin
    return max(0.0, ((1 + 2 * blaze_margin) / YUNET_BOX_RATIO - 1) / 2)