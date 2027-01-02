"""End-to-end headless UI and chart tests for the 5-screen wizard in ``apps/app.py``."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import apps.app as web_app  # noqa: E402
from src.detector import DeepfakeDetectorRouter, DetectionResult, FacePrediction  # noqa: E402
from src.explainability import FaceExplanation, ZONE_ORDER  # noqa: E402
from src.ui_shared import (  # noqa: E402
    build_multiface_rows,
    render_card_preview_html,
    render_hero_html,
    render_scan_card_html,
    render_stepper_html,
    render_verdict_banner_html,
)

_FAKE_FACE = _REPO_ROOT / "data" / "face_photos" / "fake" / "00QKZTHTLF.jpg"
_GROUP_PHOTO = _REPO_ROOT / "samples_week1_chcek" / "IMG-20250106-WA0010.jpg"
_LIPSYNC_DIR = _REPO_ROOT / "data" / "videos_track3" / "fake_lipsync"


def test_column_guides_thumbnail_and_dark_chart_builders():
    """Verify concise TL;DR + plain-English guides, scan thumbnail encoder, and dark charts."""
    assert set(web_app.COLUMN_GUIDES.keys()) == {"annotated", "overlay", "residual", "jury", "zones", "timeline"}
    for tldr, full_guide in web_app.COLUMN_GUIDES.values():
        assert len(tldr) > 10
        assert "**How to read this:**" in full_guide

    pil_sample = Image.fromarray(np.full((480, 640, 3), 120, dtype=np.uint8))
    b64 = web_app._encode_scan_thumbnail_b64(pil_sample)
    assert isinstance(b64, str) and len(b64) > 20

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    cam = np.ones((64, 64), dtype=np.float32) * 0.5
    fp = FacePrediction(0, (5, 5, 55, 55), 0.95, 16, 0.64, 85.0, 0.92, "Fake", "Fake", {"gend_ff": 0.92})
    route = DeepfakeDetectorRouter.get_route("video", "lip_sync")
    res = DetectionResult(
        modality="video",
        route=route,
        verdict="Fake",
        binary_verdict="Fake",
        p_fake=0.88,
        threshold=route.threshold,
        t_safe_real=route.t_safe_real,
        t_safe_fake=route.t_safe_fake,
        num_faces_analyzed=1,
        face_predictions=[fp],
        frame_timeline=[
            {"frame_index": 0, "timestamp_sec": 0.0, "p_fake": 0.84, "num_faces": 1},
            {"frame_index": 16, "timestamp_sec": 0.64, "p_fake": 0.92, "num_faces": 1},
        ],
    )
    exp = FaceExplanation(
        annotated_rgb=img,
        crop_rgb=img,
        cam_map=cam,
        cam_overlay_rgb=img,
        residual_map=cam,
        residual_rgb=img,
        zone_shares={z: 25.0 for z in ZONE_ORDER},
        model_jury=[{"model_key": "gend_ff", "display_name": "GenD-CLIP-FF", "p_fake": 0.92, "vote": "Flagged Fake"}],
        clarity_score=85.0,
        clarity_label="High Clarity (Sharp Face)",
        consensus_label="Single-Model Specialist",
        focus_status="Focused on Face (75%)",
        summary="Verdict: Fake",
        target_face=fp,
        frame_index=16,
        timestamp_sec=0.64,
    )

    f1 = web_app.create_jury_figure(exp, route.threshold)
    f2 = web_app.create_zones_figure(exp)
    f3 = web_app.create_timeline_figure(res, exp)
    for fig in (f1, f2, f3):
        assert len(fig.axes) >= 1
        plt.close(fig)

    # Verify shared HTML helpers, non-interactive Screen 1 asset cards, and multi-face rows
    assert "✓ 1. Media Type" in render_stepper_html(3)
    assert "3. Suspect Type" in render_stepper_html(3)
    assert "AI Deepfake Detector" in render_hero_html()
    assert "scan-beam" in render_scan_card_html("abc123")
    assert "pointer-events:none" in render_card_preview_html(
        _REPO_ROOT / "apps" / "assets" / "photo_card.jpg", "image/jpeg", "Photo preview"
    )
    assert "pointer-events:none" in render_card_preview_html(
        _REPO_ROOT / "apps" / "assets" / "video_card.gif", "image/gif", "Video preview"
    )
    banner = render_verdict_banner_html(res, exp, explain_sec=0.42)
    assert "Verdict: Fake" in banner and "0.42s" in banner
    fp2 = FacePrediction(1, (65, 5, 115, 55), 0.93, None, None, 95.0, 0.04, "Real", "Real", {"gend_ff": 0.04})
    res_multi = DetectionResult(
        modality="photo",
        route=route,
        verdict="Fake",
        binary_verdict="Fake",
        p_fake=0.92,
        threshold=route.threshold,
        t_safe_real=route.t_safe_real,
        t_safe_fake=route.t_safe_fake,
        num_faces_analyzed=2,
        face_predictions=[fp, fp2],
        elapsed_sec=1.25,
        device="cpu",
    )
    rows = build_multiface_rows(res_multi)
    assert len(rows) == 2 and rows[0]["Face"] == "F1" and rows[1]["Face"] == "F2"
    v_rows = web_app.build_video_timeline_rows(res)
    assert len(v_rows) == 2 and v_rows[0]["Frame"] == "#0" and v_rows[1]["Frame"] == "#16"


def test_wizard_screen_isolation_and_navigation():
    """Each wizard screen replaces the previous one cleanly instead of stacking vertically."""
    at = AppTest.from_file(str(_REPO_ROOT / "apps" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    # Screen 1 only
    assert any(b.key == "choose_photo_btn" for b in at.button)
    assert any(b.key == "choose_video_btn" for b in at.button)
    assert not any(b.key == "next_to_step3_btn" for b in at.button)
    assert not any(b.key == "analyze_btn" for b in at.button)
    assert len(at.sidebar.selectbox) == 0

    # Click Inspect Photo -> Screen 2 only (Screen 1 buttons gone)
    next(b for b in at.button if b.key == "choose_photo_btn").click().run()
    assert not at.exception
    assert not any(b.key == "choose_photo_btn" for b in at.button)
    assert any(b.key == "next_to_step3_btn" for b in at.button)
    assert not any(b.key == "analyze_btn" for b in at.button)

    # Empty Next click warns politely
    next(b for b in at.button if b.key == "next_to_step3_btn").click().run()
    assert any("Please upload a file" in w.value for w in at.warning)

    # Back button returns to Screen 1 cleanly
    next(b for b in at.button if b.key == "back_to_step1_btn").click().run()
    assert any(b.key == "choose_photo_btn" for b in at.button)


@pytest.mark.skipif(not _FAKE_FACE.is_file(), reason="Local benchmark fake portrait missing")
def test_e2e_wizard_photo_and_multiface_flow():
    """Run full 5-screen Photo wizard -> Verdict tabs -> Change Route -> Multi-Face switch."""
    at = AppTest.from_file(str(_REPO_ROOT / "apps" / "app.py"), default_timeout=180)
    at.run()

    # Screen 1 -> Screen 2
    next(b for b in at.button if b.key == "choose_photo_btn").click().run()
    next(sb for sb in at.selectbox if sb.key == "photo_demo_select").set_value("Sample: StyleGAN Fake Portrait")
    next(b for b in at.button if b.key == "next_to_step3_btn").click().run()
    assert not at.exception

    # Screen 3 only: uploader gone, 4 suspect buttons + Analyze visible
    assert not any(sb.key == "photo_demo_select" for sb in at.selectbox)
    assert any(b.key == "route_btn_photo_classic_gan" for b in at.button)
    next(b for b in at.button if b.key == "route_btn_photo_classic_gan").click().run()

    # Analyze -> Screen 4 scan -> auto-advances to Screen 5 verdict tabs
    next(b for b in at.button if b.key == "analyze_btn").click().run()
    assert not at.exception
    assert not any(b.key == "analyze_btn" for b in at.button)
    assert any("Quick Summary" in md.value for md in at.markdown)
    assert len(at.tabs) == 2
    guides = [md.value for md in at.markdown if "**How to read this:**" in md.value]
    assert len(guides) == 5

    # Navigate back to Screen 2, pick Multi-Face Photo, run Auto -> Screen 5 face selector
    if _GROUP_PHOTO.is_file():
        next(b for b in at.button if b.key == "back_to_step3_btn").click().run()
        next(b for b in at.button if b.key == "back_to_step2_btn").click().run()
        next(sb for sb in at.selectbox if sb.key == "photo_demo_select").set_value("Sample: Group Photo (Multi-Face)")
        next(b for b in at.button if b.key == "next_to_step3_btn").click().run()
        next(b for b in at.button if b.key == "route_btn_photo_auto").click().run()
        next(b for b in at.button if b.key == "analyze_btn").click().run()
        assert not at.exception
        face_selectors = [sb for sb in at.selectbox if "Multiple faces detected" in sb.label]
        assert len(face_selectors) == 1
        face_selectors[0].set_value(0).run()
        assert not at.exception


@pytest.mark.skipif(not _LIPSYNC_DIR.is_dir(), reason="Local Track 3 lip-sync videos missing")
def test_e2e_wizard_video_flow():
    """Run full 5-screen Video wizard on Wav2Lip .mp4 -> 16-frame timeline & 6 guides."""
    if not list(_LIPSYNC_DIR.glob("fav_wav2lip_*.mp4")):
        pytest.skip("No wav2lip clip found")

    at = AppTest.from_file(str(_REPO_ROOT / "apps" / "app.py"), default_timeout=180)
    at.run()

    next(b for b in at.button if b.key == "choose_video_btn").click().run()
    next(sb for sb in at.selectbox if sb.key == "video_demo_select").set_value("Sample: Wav2Lip Lip-Sync Fake (.mp4)")
    next(b for b in at.button if b.key == "next_to_step3_btn").click().run()
    assert any(b.key == "route_btn_video_lip_sync" for b in at.button)

    next(b for b in at.button if b.key == "route_btn_video_lip_sync").click().run()
    next(b for b in at.button if b.key == "analyze_btn").click().run()
    assert not at.exception
    guides = [md.value for md in at.markdown if "**How to read this:**" in md.value]
    assert len(guides) == 6
    assert any("Video Suspicion Over Time" in md.value for md in at.markdown)
    assert any("Sampled Extracted Frames & Detected Faces" in md.value for md in at.markdown)
    assert any("Frame-by-Frame Predictions" in md.value for md in at.markdown)
    assert len(at.dataframe) == 1


def test_exif_transpose_and_stretch_kwarg_helpers():
    """Uploaded photos honor EXIF orientation tags and stretch kwargs adapt to Streamlit signatures."""
    import io

    raw_im = Image.new("RGB", (40, 20), color=(200, 100, 50))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 deg -> swaps 40x20 into 20x40
    buf = io.BytesIO()
    raw_im.save(buf, format="JPEG", exif=exif)
    buf.seek(0)

    class _MockUpload:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def getvalue(self) -> bytes:
            return self._payload

    loaded = web_app._open_rgb_with_exif(_MockUpload(buf.getvalue()))
    assert loaded.size == (20, 40)

    def _new_widget(x, *, width="stretch"):
        return x

    def _old_widget(x, *, use_container_width=False):
        return x

    assert web_app._stretch_kwarg(_new_widget) == {"width": "stretch"}
    assert web_app._stretch_kwarg(_old_widget) == {"use_container_width": True}


def test_refresh_warmup_hidden_on_scan_and_safe_on_verdict():
    """Refresh Warmup Status stays hidden during Screen 4 scan and never re-scans on Screen 5."""
    at_s1 = AppTest.from_string(
        f"""
import sys
sys.path.insert(0, r"{_REPO_ROOT}")
import apps.app as web_app
fake_handle = web_app.WarmupHandle(router=None, done=False)
orig_fn = web_app.get_cached_warmup_handle
web_app.get_cached_warmup_handle = lambda **_: fake_handle
try:
    web_app._render_sidebar(None, current_step=1)
    web_app._render_sidebar(None, current_step=4)
finally:
    web_app.get_cached_warmup_handle = orig_fn
""",
        default_timeout=30,
    )
    at_s1.run()
    assert not at_s1.exception
    # Once on step=1 (button rendered) and NOT on step=4 (caption rendered instead)
    refresh_btns = [b for b in at_s1.sidebar.button if b.key == "refresh_warmup_btn"]
    assert len(refresh_btns) == 1
    assert any("automatically while scanning" in c.value for c in at_s1.sidebar.caption)

    # On Screen 5, clicking Refresh Warmup Status keeps existing scan result intact
    at_s5 = AppTest.from_string(
        f"""
import numpy as np
from PIL import Image
import sys
import streamlit as st
sys.path.insert(0, r"{_REPO_ROOT}")
import apps.app as web_app
from src.detector import DeepfakeDetectorRouter, DetectionResult, FacePrediction
from src.explainability import FaceExplanation, ZONE_ORDER

fake_handle = web_app.WarmupHandle(router=DeepfakeDetectorRouter(device="cpu"), done=False)
orig_fn = web_app.get_cached_warmup_handle
web_app.get_cached_warmup_handle = lambda **_: fake_handle

if "init_done" not in st.session_state:
    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    cam = np.ones((64, 64), dtype=np.float32) * 0.5
    fp = FacePrediction(0, (5, 5, 55, 55), 0.95, None, None, 85.0, 0.12, "Real", "Real", {{"xade": 0.12}})
    route = DeepfakeDetectorRouter.get_route("photo", "classic_gan")
    res = DetectionResult("photo", route, "Real", "Real", 0.12, route.threshold, route.t_safe_real, route.t_safe_fake, 1, [fp])
    exp = FaceExplanation(
        annotated_rgb=img, crop_rgb=img, cam_map=cam, cam_overlay_rgb=img,
        residual_map=cam, residual_rgb=img,
        zone_shares={{z: 25.0 for z in ZONE_ORDER}},
        model_jury=[{{"model_key": "xade", "display_name": "XADE-EffNetB4", "p_fake": 0.12, "vote": "Rated Real"}}],
        clarity_score=85.0, clarity_label="High Clarity (Sharp Face)",
        consensus_label="Single-Model Specialist", focus_status="Focused on Face (75%)",
        summary="Verdict: Real", target_face=fp,
    )
    st.session_state["init_done"] = True
    st.session_state["wizard_step"] = 5
    st.session_state["selected_modality"] = "photo"
    st.session_state["active_scan_id"] = "scan-abc"
    st.session_state["staged_media"] = {{"modality": "photo", "source_label": "dummy.jpg", "pil_img": Image.fromarray(img)}}
    st.session_state["last_analysis"] = {{
        "scan_id": "scan-abc", "modality": "photo", "route_key": "classic_gan",
        "result": res, "exp": exp, "explain_sec": 0.5,
    }}

try:
    web_app.run_app()
finally:
    web_app.get_cached_warmup_handle = orig_fn
""",
        default_timeout=30,
    )
    at_s5.run()
    assert not at_s5.exception
    next(b for b in at_s5.sidebar.button if b.key == "refresh_warmup_btn").click().run()
    assert not at_s5.exception
    assert at_s5.session_state["wizard_step"] == 5
    assert at_s5.session_state["last_analysis"]["scan_id"] == "scan-abc"
