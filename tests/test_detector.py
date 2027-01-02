"""Unit and live-model integration tests for ``src.detector``."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.detector import (  # noqa: E402
    DEFAULT_N_FRAMES,
    DEFAULT_VIDEO_MAX_FACES_PER_FRAME,
    MODEL_SPECS,
    ROUTE_SPECS,
    VIDEO_AGGREGATION,
    DeepfakeDetectorRouter,
    LoadedDetector,
    _find_fake_label_index,
    classify_score,
)
from src.face_extractor import (  # noqa: E402
    MediaPipeFaceExtractor,
    validate_video_upload,
)

_SAMPLE_GROUP_PHOTO = _REPO_ROOT / "samples_week1_chcek" / "IMG-20250106-WA0010.jpg"
_SAMPLE_VIDEO = _REPO_ROOT / "samples_week1_chcek" / "001.mp4"


def _make_stub_router(score_table: dict[str, list[float]], **kwargs) -> tuple[DeepfakeDetectorRouter, list[str]]:
    """Create a router backed by deterministic stub weights & scores (no HF I/O)."""
    load_calls: list[str] = []

    def _stub_loader(model_key: str, device: str) -> LoadedDetector:
        load_calls.append(model_key)
        return LoadedDetector(spec=MODEL_SPECS[model_key], device=device, model=nn.Identity())

    def _stub_scorer(det: LoadedDetector, crops, batch_size: int) -> np.ndarray:
        vals = score_table[det.spec.key]
        if len(vals) == 1 and len(crops) > 1:
            return np.full(len(crops), vals[0], dtype=np.float64)
        return np.asarray(vals[: len(crops)], dtype=np.float64)

    router = DeepfakeDetectorRouter(
        device="cpu",
        loader_fn=_stub_loader,
        scorer_fn=_stub_scorer,
        **kwargs,
    )
    return router, load_calls


def test_locked_routing_table_values():
    """Verify calibrated Option B bands, model tuples, and video defaults match Week 3 calibration."""
    assert DEFAULT_N_FRAMES == 16
    assert VIDEO_AGGREGATION == "mean"
    assert DEFAULT_VIDEO_MAX_FACES_PER_FRAME == 3
    assert len(MODEL_SPECS) == 4
    assert len(ROUTE_SPECS) == 8

    expected = {
        ("photo", "classic_gan"): (("hamzenium", "community_forensics", "xade"), 0.5134, 0.5904, 0.5904),
        ("photo", "modern_genai"): (("hamzenium", "community_forensics", "xade"), 0.0338, 0.0824, 0.3438),
        ("photo", "face_swap"): (("hamzenium", "gend_ff"), 0.3766, 0.4140, 0.5466),
        ("photo", "auto"): (("hamzenium", "community_forensics", "xade", "gend_ff"), 0.1388, 0.3355, 0.4265),
        ("video", "face_swap"): (("hamzenium", "gend_ff"), 0.3901, 0.4318, 0.5942),
        ("video", "genai"): (("community_forensics",), 0.0284, 0.0480, 0.3042),
        ("video", "lip_sync"): (("gend_ff",), 0.3677, 0.4508, 0.4762),
        ("video", "auto"): (("hamzenium", "community_forensics", "gend_ff"), 0.1780, 0.2602, 0.4094),
    }
    for key, (models, t_real, threshold, t_fake) in expected.items():
        spec = ROUTE_SPECS[key]
        assert spec.models == models
        assert spec.t_safe_real == pytest.approx(t_real)
        assert spec.threshold == pytest.approx(threshold)
        assert spec.t_safe_fake == pytest.approx(t_fake)


def test_classify_score_four_classes():
    """Verify 4 human-facing verdict classes across Option B safety bands."""
    route = ROUTE_SPECS[("video", "genai")]  # (0.0284, 0.0480, 0.3042)
    assert classify_score(0.010, route) == ("Real", "Real")
    assert classify_score(0.035, route) == ("Likely Real (Inspection Requested)", "Real")
    assert classify_score(0.120, route) == ("Likely Fake (Inspection Requested)", "Fake")
    assert classify_score(0.450, route) == ("Fake", "Fake")

    # Classic GAN collapses threshold == t_safe_fake cleanly
    gan_route = ROUTE_SPECS[("photo", "classic_gan")]  # (0.5134, 0.5904, 0.5904)
    assert classify_score(0.550, gan_route) == ("Likely Real (Inspection Requested)", "Real")
    assert classify_score(0.5904, gan_route) == ("Fake", "Fake")


@pytest.mark.parametrize(
    "id2label,expected_idx",
    [
        ({0: "real", 1: "fake"}, 1),
        ({0: "Fake", 1: "Real"}, 0),
        ({0: "human", 1: "artificial"}, 1),
        ({0: "Deepfake", 1: "Original"}, 0),
    ],
)
def test_find_fake_label_index(id2label, expected_idx):
    assert _find_fake_label_index(id2label) == expected_idx


def test_find_fake_label_index_rejects_ambiguous_labels():
    with pytest.raises(ValueError, match="Could not infer fake class index"):
        _find_fake_label_index({0: "LABEL_0", 1: "LABEL_1"})


def test_validation_errors():
    with pytest.raises(ValueError, match="Unsupported device"):
        DeepfakeDetectorRouter(device="tpu")
    with pytest.raises(ValueError, match="batch_size"):
        DeepfakeDetectorRouter(batch_size=0)
    with pytest.raises(ValueError, match="num_threads"):
        DeepfakeDetectorRouter(device="cpu", num_threads=0)
    with pytest.raises(ValueError, match="Unknown route_key"):
        DeepfakeDetectorRouter.get_route("photo", "lip_sync")


def test_lazy_loading_and_cache_eviction():
    scores = {k: [0.25] for k in MODEL_SPECS}
    router, load_calls = _make_stub_router(scores, keep_models_cached=True)
    with router:
        crops = [np.zeros((224, 224, 3), dtype=np.uint8)]
        router.score_crops(crops, ("hamzenium", "gend_ff"))
        assert load_calls == ["hamzenium", "gend_ff"]

        # Second call reuses cached instances
        router.score_crops(crops, ("hamzenium", "gend_ff", "hamzenium"))
        assert load_calls == ["hamzenium", "gend_ff"]

        router.unload_model("gend_ff")
        router.score_crops(crops, ("hamzenium", "gend_ff"))
        assert load_calls == ["hamzenium", "gend_ff", "gend_ff"]

        router.clear_cache()
        assert len(router._models) == 0


def test_non_caching_mode_reloads_cleanly():
    scores = {k: [0.5] for k in MODEL_SPECS}
    router, load_calls = _make_stub_router(scores, keep_models_cached=False)
    with router:
        crops = [np.zeros((224, 224, 3), dtype=np.uint8)]
        router.score_crops(crops, ("community_forensics",))
        router.score_crops(crops, ("community_forensics",))
        assert load_calls == ["community_forensics", "community_forensics"]
        assert len(router._models) == 0


def test_photo_no_face_returns_clean_result():
    scores = {k: [0.9] for k in MODEL_SPECS}
    router, load_calls = _make_stub_router(scores)
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    with router:
        res = router.predict_photo(blank, route_key="classic_gan")
    assert res.verdict == "No Face Detected"
    assert res.p_fake is None
    assert res.num_faces_analyzed == 0
    assert load_calls == []


@pytest.mark.skipif(not _SAMPLE_GROUP_PHOTO.is_file(), reason="Sample group photo missing")
def test_photo_multiface_policies_and_pil_input():
    # 3 faces detected on IMG-20250106-WA0010.jpg; make face 0 real (0.1), face 1 fake (0.9), face 2 real (0.2)
    scores = {
        "hamzenium": [0.1, 0.9, 0.2],
        "gend_ff": [0.1, 0.9, 0.2],
    }
    router, _ = _make_stub_router(scores)
    with router, Image.open(_SAMPLE_GROUP_PHOTO) as im:
        res_max = router.predict_photo(im, route_key="face_swap", multi_face_policy="max")
        res_mean = router.predict_photo(im, route_key="face_swap", multi_face_policy="mean")
        res_primary = router.predict_photo(im, route_key="face_swap", multi_face_policy="primary")

    assert res_max.num_faces_analyzed >= 2
    assert res_max.verdict == "Fake"
    assert res_max.p_fake == pytest.approx(0.9)
    assert res_mean.p_fake < res_max.p_fake
    assert res_primary.num_faces_analyzed == res_max.num_faces_analyzed
    with pytest.raises(ValueError, match="multi_face_policy"):
        with router:
            router.predict_photo(_SAMPLE_GROUP_PHOTO, route_key="face_swap", multi_face_policy="bad")  # type: ignore[arg-type]


@pytest.mark.skipif(not _SAMPLE_VIDEO.is_file(), reason="Sample video 001.mp4 missing")
def test_video_routing_fixed_16_frames_mean():
    scores = {"community_forensics": [0.12]}
    router, _ = _make_stub_router(scores)
    with router:
        res = router.predict_video(_SAMPLE_VIDEO, route_key="genai")

    assert res.modality == "video"
    assert res.route.route_key == "genai"
    assert res.threshold == pytest.approx(0.0480)
    assert res.t_safe_real == pytest.approx(0.0284)
    assert res.t_safe_fake == pytest.approx(0.3042)
    assert res.verdict == "Likely Fake (Inspection Requested)"
    assert res.binary_verdict == "Fake"
    assert res.p_fake == pytest.approx(0.12)
    assert res.num_faces_analyzed == 16
    assert len(res.frame_timeline) == 16
    assert res.metadata["n_frames_target"] == 16
    assert res.metadata["aggregation"] == "mean"
    assert res.metadata["frame_face_fusion"] == "max"
    assert res.metadata["max_faces_per_frame"] == 3


def test_video_upload_guardrails_mp4_size_duration(tmp_path):
    """Ensure .mkv/.avi are rejected, oversized/long clips fail cleanly, and .mp4 passes."""
    mkv = tmp_path / "screen_recording.mkv"
    mkv.write_bytes(b"fake-bytes")
    with pytest.raises(ValueError, match="Unsupported video format"):
        validate_video_upload(mkv)

    if _SAMPLE_VIDEO.is_file():
        with pytest.raises(ValueError, match="too large"):
            validate_video_upload(_SAMPLE_VIDEO, max_size_mb=0.001)
        with pytest.raises(ValueError, match="exceeds"):
            validate_video_upload(_SAMPLE_VIDEO, max_duration_sec=0.1)
        info = validate_video_upload(_SAMPLE_VIDEO)
        assert float(info["size_mb"]) < 50.0


@pytest.mark.skipif(not _SAMPLE_GROUP_PHOTO.is_file(), reason="Sample group photo missing")
def test_video_multiface_3_max_per_frame_fusion(tmp_path):
    """Verify multi-face video clips take max(p_fake) per frame (up to 3 faces) before temporal mean."""
    import cv2

    bgr = cv2.imread(str(_SAMPLE_GROUP_PHOTO), cv2.IMREAD_COLOR)
    clip = tmp_path / "group_3faces.mp4"
    h, w = bgr.shape[:2]
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    try:
        for _ in range(4):
            writer.write(bgr)
    finally:
        writer.release()

    # For each of 4 frames with 3 faces (12 crops total): face 0=0.05, face 1=0.92, face 2=0.10
    per_face = [0.05, 0.92, 0.10] * 4
    scores = {"hamzenium": per_face, "gend_ff": per_face}
    router, _ = _make_stub_router(scores)
    with router:
        res = router.predict_video(clip, route_key="face_swap")

    assert len(res.frame_timeline) == 4
    assert all(row["num_faces"] >= 2 for row in res.frame_timeline)
    assert res.p_fake == pytest.approx(0.92)
    assert res.verdict == "Fake"
    assert res.binary_verdict == "Fake"


@pytest.mark.skipif(not _SAMPLE_GROUP_PHOTO.is_file(), reason="Sample photo missing")
def test_detection_downscale_keeps_fullres_crops():
    """Verify detection_max_dim=720 detects boxes on downscaled 1920x1440 input while slicing native crops."""
    import cv2

    bgr = cv2.imread(str(_SAMPLE_GROUP_PHOTO), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    upscaled = cv2.resize(rgb, (1920, 1440), interpolation=cv2.INTER_LINEAR)

    with MediaPipeFaceExtractor(output_size=None, detection_max_dim=720) as ext:
        faces = ext.extract_from_rgb(upscaled)
    assert len(faces) >= 2
    # On 720x540 detection copy the face is ~110px, so >224 proves full-res slicing on 1920x1440
    assert min(faces[0].crop_rgb.shape[:2]) > 224


# --- Live End-to-End Integration Check Across All 4 Cached Models ---
_REAL_FACE = _REPO_ROOT / "data" / "face_photos" / "real" / "00113.jpg"
_FAKE_FACE = _REPO_ROOT / "data" / "face_photos" / "fake" / "00QKZTHTLF.jpg"
_HAS_REAL_FAKE_PHOTOS = _REAL_FACE.is_file() and _FAKE_FACE.is_file()
_LIPSYNC_FAKE = _REPO_ROOT / "data" / "videos_track3" / "fake_lipsync"


@pytest.mark.skipif(not _HAS_REAL_FAKE_PHOTOS, reason="Local benchmark photos not present")
def test_live_all_four_models_on_photo_auto_route():
    """Verify all 4 real HF models load & discriminate real vs fake StyleGAN faces cleanly."""
    with DeepfakeDetectorRouter(device="auto", num_threads=2, keep_models_cached=True) as router:
        res_real = router.predict_photo(_REAL_FACE, route_key="auto")
        res_fake = router.predict_photo(_FAKE_FACE, route_key="auto")

    assert res_real.binary_verdict == "Real"
    assert res_fake.binary_verdict == "Fake"
    assert set(res_real.model_scores.keys()) == {"hamzenium", "community_forensics", "xade", "gend_ff"}
    assert res_real.p_fake is not None and res_fake.p_fake is not None
    assert res_real.p_fake < res_real.threshold < res_fake.p_fake


@pytest.mark.skipif(not _LIPSYNC_FAKE.is_dir(), reason="Local Track 3 lip-sync videos not present")
def test_live_video_lip_sync_route():
    """Verify Track 3 GenD-CLIP-FF video route end-to-end on a Wav2Lip clip."""
    clips = sorted(_LIPSYNC_FAKE.glob("fav_wav2lip_*.mp4"))
    if not clips:
        pytest.skip("No wav2lip clip found")
    with DeepfakeDetectorRouter(device="auto", num_threads=2, keep_models_cached=False) as router:
        res = router.predict_video(clips[0], route_key="lip_sync")

    assert res.num_faces_analyzed == 16
    assert len(res.frame_timeline) == 16
    assert set(res.model_scores.keys()) == {"gend_ff"}
    assert res.p_fake is not None and 0.0 <= res.p_fake <= 1.0


def test_warmup_preloads_thread_safely_and_respects_stop_event():
    """Verify warmup caches models, emits progress, stops cleanly, and avoids double-loads."""
    import threading
    import time as _t

    scores = {k: [0.5] for k in MODEL_SPECS}
    load_calls: list[str] = []

    def slow_loader(model_key: str, device: str):
        _t.sleep(0.03)
        load_calls.append(model_key)
        return _make_stub_router(scores)[0]._loader_fn(model_key, device)

    events: list[tuple[int, int, str]] = []
    router, _ = _make_stub_router(scores)
    router._loader_fn = slow_loader
    with router:
        t1 = threading.Thread(target=lambda: router.get_model("hamzenium"))
        t2 = threading.Thread(target=lambda: router.get_model("hamzenium"))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        assert load_calls.count("hamzenium") == 1

        warmed = router.warmup(
            model_keys=("hamzenium", "xade"),
            progress_callback=lambda done_n, total_n, lbl: events.append((done_n, total_n, lbl)),
        )
        assert warmed == ["hamzenium", "xade"]
        assert events[-1][0] == 2 and events[-1][1] == 2

        stop = threading.Event()
        stop.set()
        aborted = router.warmup(model_keys=("community_forensics", "gend_ff"), stop_event=stop)
        assert aborted == []

