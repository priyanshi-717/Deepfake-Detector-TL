"""Unit and live-model integration tests for ``src.explainability``."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.detector import DeepfakeDetectorRouter, DetectionResult, FacePrediction, LoadedDetector, ModelSpec  # noqa: E402
from src.explainability import (  # noqa: E402
    ZONE_ORDER,
    annotate_faces,
    assess_face_clarity,
    build_model_jury,
    compute_forensic_residual,
    compute_gradcam_map,
    compute_zone_shares,
    explain_photo,
    explain_video,
    overlay_heatmap,
    summarize_explanation,
)

_FAKE_FACE = _REPO_ROOT / "data" / "face_photos" / "fake" / "00QKZTHTLF.jpg"
_LIPSYNC_FAKE = _REPO_ROOT / "data" / "videos_track3" / "fake_lipsync"


def test_assess_face_clarity_tiers():
    """Verify clarity score differentiates smooth/blurry crops from crisp textured crops."""
    blurry = np.full((128, 128, 3), 120, dtype=np.uint8)
    s_blur, lbl_blur = assess_face_clarity(blurry)
    assert s_blur < 20.0
    assert "Blurry" in lbl_blur

    rng = np.random.default_rng(7)
    sharp = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    s_sharp, lbl_sharp = assess_face_clarity(sharp)
    assert s_sharp >= 80.0
    assert "High Clarity" in lbl_sharp

    res_norm, res_rgb = compute_forensic_residual(sharp)
    assert res_norm.shape == (128, 128)
    assert 0.0 <= float(res_norm.min()) <= float(res_norm.max()) <= 1.0
    assert res_rgb.shape == (128, 128, 3)


def test_overlay_heatmap_preserves_low_activation_pixels():
    """Pixels below activation_floor stay clean original while hot regions blend."""
    crop = np.full((100, 100, 3), 120, dtype=np.uint8)
    cam = np.zeros((100, 100), dtype=np.float32)
    cam[70:90, 30:70] = 0.95
    out = overlay_heatmap(crop, cam, alpha=0.6, activation_floor=0.22)
    assert np.array_equal(out[:60, :, :], crop[:60, :, :])
    assert not np.array_equal(out[75:85, 40:60, :], crop[75:85, 40:60, :])

    with pytest.raises(ValueError, match="alpha"):
        overlay_heatmap(crop, cam, alpha=1.5)


def test_jury_zone_shares_and_plain_summary():
    """Verify model jury consensus/disagreement, zone shares, and caution flags."""
    cam = np.zeros((100, 100), dtype=np.float32)
    cam[66:84, 30:70] = 1.0  # Mouth & Jawline
    shares = compute_zone_shares(cam)
    assert tuple(shares.keys()) == ZONE_ORDER
    assert shares["Mouth & Jawline"] > 90.0
    assert abs(sum(shares.values()) - 100.0) < 0.5

    route = DeepfakeDetectorRouter.get_route("photo", "auto")
    fp = FacePrediction(
        face_index=0,
        bbox=(10, 10, 90, 90),
        confidence=0.95,
        frame_index=None,
        timestamp_sec=None,
        sharpness=4.6,
        p_fake=0.368,
        verdict="Likely Fake (Inspection Requested)",
        binary_verdict="Fake",
        model_scores={"hamzenium": 0.04, "community_forensics": 0.001, "xade": 0.96, "gend_ff": 0.47},
    )
    res = DetectionResult(
        modality="photo",
        route=route,
        verdict=fp.verdict,
        binary_verdict="Fake",
        p_fake=0.368,
        threshold=route.threshold,
        t_safe_real=route.t_safe_real,
        t_safe_fake=route.t_safe_fake,
        num_faces_analyzed=1,
        face_predictions=[fp],
    )
    jury, consensus = build_model_jury(fp, route.threshold)
    assert len(jury) == 4
    assert consensus == "Split Jury (2/4 flagged)"

    focus_status, summary = summarize_explanation(
        result=res,
        target_face=fp,
        zone_shares=shares,
        clarity_score=4.6,
        clarity_label="Low Detail / Blurry Crop",
        model_jury=jury,
        consensus_label=consensus,
    )
    assert "Focused on Face" in focus_status
    assert "Split Jury" in summary
    assert "Mouth & Jawline" in summary
    assert "Low Detail / Blurry Crop" in summary

    bg_shares = {"Eyes & Forehead": 15.0, "Nose & Cheeks": 15.0, "Mouth & Jawline": 20.0, "Outer Edge / Background": 50.0}
    caution_focus, caution_summary = summarize_explanation(
        res, fp, bg_shares, 120.0, "High Clarity (Sharp Face)", jury, consensus
    )
    assert "Caution" in caution_focus
    assert "outer border/background" in caution_summary


def test_annotate_faces_draws_non_destructive_boxes():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    preds = [
        FacePrediction(0, (30, 40, 140, 180), 0.92, None, None, 40.0, 0.05, "Real", "Real", {"hamzenium": 0.05}),
        FacePrediction(1, (200, 5, 320, 150), 0.88, None, None, 35.0, 0.91, "Fake", "Fake", {"hamzenium": 0.91}),
    ]
    out = annotate_faces(img, preds)
    assert out.shape == img.shape
    assert np.all(img == 0)
    assert int(out.sum()) > 0


@pytest.mark.skipif(not _FAKE_FACE.is_file(), reason="Local benchmark fake face missing")
def test_live_all_four_models_sensitivity_and_explain_photo():
    """Verify sensitivity maps, jury votes, clarity, and plain summary across all 4 models."""
    with DeepfakeDetectorRouter(device="auto", num_threads=2, keep_models_cached=True) as router:
        res = router.predict_photo(_FAKE_FACE, route_key="auto")
        exp = explain_photo(router, _FAKE_FACE, res)

    assert exp is not None
    assert set(exp.per_model_cams.keys()) == {"hamzenium", "community_forensics", "xade", "gend_ff"}
    assert all(float(c.max()) > 0.0 and float(c.std()) > 0.01 for c in exp.per_model_cams.values())
    assert exp.cam_map.shape == (224, 224)
    assert float(exp.cam_map.max()) > 0.0
    assert exp.residual_rgb.shape == (224, 224, 3)
    assert len(exp.model_jury) == 4
    assert len(exp.zone_shares) == 4
    assert exp.clarity_score > 0.0
    assert "Verdict:" in exp.summary


@pytest.mark.skipif(not _LIPSYNC_FAKE.is_dir(), reason="Local Track 3 lip-sync videos not present")
def test_live_explain_video_lip_sync():
    clips = sorted(_LIPSYNC_FAKE.glob("fav_wav2lip_*.mp4"))
    if not clips:
        pytest.skip("No wav2lip clip found")
    with DeepfakeDetectorRouter(device="auto", num_threads=2, keep_models_cached=False) as router:
        res = router.predict_video(clips[0], route_key="lip_sync")
        exp = explain_video(router, clips[0], res)

    assert exp is not None
    assert exp.frame_index is not None
    assert exp.cam_map.shape == (224, 224)
    assert float(exp.cam_map.max()) > 0.0
    assert exp.residual_rgb.shape == (224, 224, 3)
    assert len(exp.model_jury) == 1
    assert "Video consistency:" in exp.summary
    assert len(exp.sampled_frame_previews) >= 2
    assert all(
        item["annotated_rgb"].ndim == 3 and item["face_crop_rgb"] is not None
        for item in exp.sampled_frame_previews
    )
    assert any(item["frame_index"] == exp.frame_index for item in exp.sampled_frame_previews)


def test_gradcam_supports_transformers_4x_and_5x_vit_layouts():
    """Verify GradCAM resolves both legacy ``vit.encoder.layer`` (4.x) and ``vit.layers`` (5.x)."""
    import torch
    import torch.nn as nn

    class _FakeBlock(nn.Module):
        def __init__(self, return_tuple: bool) -> None:
            super().__init__()
            self.proj = nn.Linear(8, 8)
            self.return_tuple = return_tuple

        def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor]:
            out = self.proj(x)
            return (out,) if self.return_tuple else out

    class _FakeBatch(dict):
        def to(self, device):
            return self

    class _FakeProcessor:
        def __call__(self, images, return_tensors="pt"):
            arr = torch.ones((len(images), 3, 28, 28), dtype=torch.float32)
            return _FakeBatch({"pixel_values": arr})

    class _FakeViT4x(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Module()
            self.encoder.layer = nn.ModuleList([_FakeBlock(return_tuple=True), _FakeBlock(return_tuple=True)])
            self.patch = nn.Conv2d(3, 8, kernel_size=14, stride=14)
            self.cls = nn.Parameter(torch.ones(1, 1, 8))

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            patches = self.patch(pixel_values).flatten(2).transpose(1, 2)  # (B, 4, 8)
            tokens = torch.cat([self.cls.expand(patches.shape[0], -1, -1), patches], dim=1)
            for blk in self.encoder.layer:
                tokens = blk(tokens)[0]
            return tokens[:, 0, :]

    class _FakeViT5x(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeBlock(return_tuple=False), _FakeBlock(return_tuple=False)])
            self.patch = nn.Conv2d(3, 8, kernel_size=14, stride=14)
            self.cls = nn.Parameter(torch.ones(1, 1, 8))

        def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
            patches = self.patch(pixel_values).flatten(2).transpose(1, 2)
            tokens = torch.cat([self.cls.expand(patches.shape[0], -1, -1), patches], dim=1)
            for blk in self.layers:
                tokens = blk(tokens)
            return tokens[:, 0, :]

    class _Classifier(nn.Module):
        def __init__(self, vit_mod: nn.Module) -> None:
            super().__init__()
            self.vit = vit_mod
            self.head = nn.Linear(8, 2)

        def forward(self, pixel_values: torch.Tensor):
            feats = self.vit(pixel_values)
            out = type("Out", (), {})()
            out.logits = self.head(feats)
            return out

    crop = np.full((64, 64, 3), 140, dtype=np.uint8)
    for label, vit_mod in (("4x", _FakeViT4x()), ("5x", _FakeViT5x())):
        det = LoadedDetector(
            spec=ModelSpec(label, f"mock/{label}", f"Mock-{label}", "hf_softmax", 1.0, "ViT"),
            device="cpu",
            model=_Classifier(vit_mod).eval(),
            processor=_FakeProcessor(),
            fake_idx=1,
            class_names=["Real", "Fake"],
        )
        cam = compute_gradcam_map(det, crop)
        assert cam.shape == (64, 64)
        assert 0.0 <= float(cam.min()) <= float(cam.max()) <= 1.0
