import src.envsetup  # noqa: F401  (must be first)
import sys
from pathlib import Path

import numpy as np

from src.config import MediaLimits
from src.pipeline.faces import MediaPipeFaceDetector
from src.pipeline.media import sample_video
from src.pipeline.profiling import StageTimer
from src.pipeline.tracking import Detection, link_tracks

lim, meta = MediaLimits(), {}
det = MediaPipeFaceDetector(lim)
raw = sample_video(Path(sys.argv[1]), lim, StageTimer(), meta)
dummy = np.zeros((1, 1, 3), np.uint8)
per = [[Detection(i, t, f.box, f.score, dummy) for f in det.detect(b)] for i, t, b in raw]
link_tracks(per, lim.track_min_affinity, lim.track_max_gap)
print(meta)
for dets, (idx, t, _) in zip(per, raw):
    print(f"{idx:>5} {t:>6.1f}  " + "  ".join(f"T{d.track_id}:{d.box}" for d in dets))