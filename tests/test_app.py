from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest
from streamlit.testing.v1 import AppTest

import app as app_module
from src.detector import ClassificationPrediction, DeepfakeDetector
from src.face_detector import DetectedFace, FaceBox


def test_app_boots_cleanly_with_css_and_no_em_dashes() -> None:
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    all_markdown = "\n".join(m.value for m in at.markdown)
    assert "backdrop-filter: blur(12px)" in all_markdown
    assert "#F4F7FA" in all_markdown
    assert "—" not in all_markdown

    at.sidebar.radio[0].set_value("Single Model").run()
    assert not at.exception


def test_build_analyzer_does_not_mutate_detector_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    det = DeepfakeDetector("community_vit", device="cpu", threshold=0.5)
    monkeypatch.setattr(app_module, "get_cached_detector", lambda key: det)

    analyzer = app_module.build_analyzer(
        ["community_vit"],
        backend="haar",
        margin_ratio=0.3,
        threshold=0.65,
    )
    assert analyzer.threshold == 0.65
    assert det.threshold == 0.5


def test_app_sample_media_and_session_state_persistence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    img_path = samples_dir / "sample_face.png"
    Image.new("RGB", (120, 120), color=(110, 130, 150)).save(img_path)

    vid_path = samples_dir / "sample_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 120))
    for i in range(8):
        writer.write(np.full((120, 120, 3), fill_value=i * 25, dtype=np.uint8))
    writer.release()

    predict_calls = {"count": 0}

    def _fake_load(self) -> None:
        self._processor = object()
        self._model = object()

    def _fake_predict_batch(self, images, threshold=None, batch_size=8):
        predict_calls["count"] += 1
        score = 0.85 if self.config.key == "community_vit" else 0.30
        active_t = self.threshold if threshold is None else threshold
        verdict = "Fake" if score >= active_t else "Real"
        return [
            ClassificationPrediction(
                model_key=self.config.key,
                model_name=self.config.display_name,
                label=verdict,
                fake_probability=score,
                real_probability=round(1.0 - score, 4),
                raw_scores={"Fake": score, "Real": round(1.0 - score, 4)},
            )
            for _ in images
        ]

    def _fake_detect_faces(self, image, largest_only=False, max_faces=None):
        box = FaceBox(x1=10, y1=10, x2=90, y2=90, confidence=0.95)
        crop = image.crop((box.x1, box.y1, box.x2, box.y2))
        return [DetectedFace(box=box, padded_box=box, crop=crop, backend="haar")]

    monkeypatch.setattr(DeepfakeDetector, "load", _fake_load)
    monkeypatch.setattr(DeepfakeDetector, "predict_batch", _fake_predict_batch)
    monkeypatch.setattr(app_module.FaceExtractor, "detect_faces", _fake_detect_faces)

    script_src = (
        "from pathlib import Path\n"
        "import app as _app\n"
        f"_app.SAMPLES_DIR = Path({str(samples_dir)!r})\n"
        "_app.main()\n"
    )
    at = AppTest.from_string(script_src, default_timeout=20)
    at.run()
    assert not at.exception

    # Selecting a sample image triggers inference once across the 2 models.
    at.selectbox(key="sample_image_select").set_value("sample_face.png").run()
    assert not at.exception
    assert "image_analysis_cache" in at.session_state
    calls_after_img = predict_calls["count"]
    assert calls_after_img == 2

    # Adjusting video sampling slider must not re-run image inference.
    at.sidebar.slider[2].set_value(8).run()
    assert not at.exception
    assert predict_calls["count"] == calls_after_img

    # Model disagreement callout (>= 0.30 spread between 0.85 and 0.30) must appear.
    warnings_text = "\n".join(w.value for w in at.warning)
    assert "Model disagreement" in warnings_text

    # Select sample video and run analysis.
    at.selectbox(key="sample_video_select").set_value("sample_clip.mp4").run()
    at.button(key="analyze_video_btn").click().run()
    assert not at.exception
    assert "video_analysis_cache" in at.session_state

    # Rerun without clicking Analyze Video; video results stay in session_state
    # and an info banner notes that sidebar settings changed.
    at.sidebar.slider[2].set_value(10).run()
    assert not at.exception
    assert "video_analysis_cache" in at.session_state
    assert any("Sidebar settings changed" in info.value for info in at.info)
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Face Frames"] == "8 / 8"
    assert "Frame Score Std" in metric_labels

    # Single Model mode omits the redundant Ensemble chart column.
    at.sidebar.radio[0].set_value("Single Model").run()
    at.button(key="analyze_video_btn").click().run()
    assert not at.exception
    vid_res = at.session_state["video_analysis_cache"]["result"]
    assert len(vid_res.model_summaries) == 1


def test_app_fallback_and_truncation_warnings_and_single_image_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir()
    Image.new("RGB", (100, 100), color=(80, 90, 100)).save(samples_dir / "noface.png")

    vid_path = samples_dir / "long_clip.mp4"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (100, 100))
    for i in range(6):
        writer.write(np.full((100, 100, 3), fill_value=i * 30, dtype=np.uint8))
    writer.release()

    monkeypatch.setattr(
        DeepfakeDetector,
        "load",
        lambda self: setattr(self, "_processor", object()) or setattr(self, "_model", object()),
    )
    monkeypatch.setattr(
        DeepfakeDetector,
        "predict_batch",
        lambda self, images, threshold=None, batch_size=8: [
            ClassificationPrediction(
                model_key=self.config.key,
                model_name=self.config.display_name,
                label="Real",
                fake_probability=0.2,
                real_probability=0.8,
                raw_scores={"Fake": 0.2, "Real": 0.8},
            )
            for _ in images
        ],
    )
    # Return no faces so full-frame fallback activates.
    monkeypatch.setattr(app_module.FaceExtractor, "detect_faces", lambda *args, **kwargs: [])

    script_src = (
        "from pathlib import Path\n"
        "import app as _app\n"
        f"_app.SAMPLES_DIR = Path({str(samples_dir)!r})\n"
        "_app.main()\n"
    )
    at = AppTest.from_string(script_src, default_timeout=20)
    at.run()

    at.selectbox(key="sample_image_select").set_value("noface.png").run()
    assert not at.exception
    # On fallback, "Detected Faces" subheader must NOT render (no duplicate image).
    subheaders = [s.value for s in at.subheader]
    assert "Original Image" in subheaders
    assert "Full-Frame Fallback Analysis" in subheaders
    assert "Detected Faces" not in subheaders

    # Video fallback triggers warning and shows 0 / 6 faces detected.
    at.selectbox(key="sample_video_select").set_value("long_clip.mp4").run()
    at.button(key="analyze_video_btn").click().run()
    assert not at.exception
    warnings_text = "\n".join(w.value for w in at.warning)
    assert "Full-frame fallback was used" in warnings_text
    metric_labels = {m.label: m.value for m in at.metric}
    assert metric_labels["Face Frames"] == "0 / 6"

