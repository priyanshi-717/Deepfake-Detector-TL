from __future__ import annotations

import json
from pathlib import Path
import sys

from PIL import Image
import pytest

from scripts import analyze_media, evaluate_benchmark, extract_faces
from src.detector import ClassificationPrediction
from src.face_detector import DetectedFace, FaceBox
from src.forensics import ForensicsReport
from src.pipeline import FaceAnalysisResult, ImageAnalysisResult


def _stub_image_result(fallback: bool, include_forensics: bool) -> ImageAnalysisResult:
    crop = Image.new("RGB", (64, 64), color=(120, 120, 120))
    box = FaceBox(x1=0, y1=0, x2=64, y2=64, confidence=0.95)
    pred = ClassificationPrediction(
        model_key="community_vit",
        model_name="CommunityForensics ViT-Small",
        label="Fake",
        fake_probability=0.82,
        real_probability=0.18,
        raw_scores={"Fake": 0.82, "Real": 0.18},
    )
    forensics = (
        ForensicsReport(
            high_freq_ratio=0.15,
            center_sharpness=40.0,
            border_sharpness=20.0,
            boundary_sharpness_ratio=2.0,
            noise_residual_std=4.5,
            spectrum_image=Image.new("RGB", (224, 224)),
            crop_resolution=(64, 64),
            interpretation_hint="Low-resolution crop.",
        )
        if include_forensics
        else None
    )
    face = FaceAnalysisResult(
        face_index=0,
        box=box,
        padded_box=box,
        backend="full_frame" if fallback else "haar",
        crop=crop,
        predictions={"community_vit": pred},
        fake_probability=0.82,
        real_probability=0.18,
        verdict="Fake",
        forensics=forensics,
    )
    return ImageAnalysisResult(
        annotated_image=crop,
        faces=[face],
        used_full_frame_fallback=fallback,
        verdict="Fake",
        fake_probability=0.82,
        real_probability=0.18,
        model_summaries={"community_vit": 0.82},
    )


def test_analyze_media_cli_flags_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (80, 80), color=(50, 80, 110)).save(img_path)
    out_json = tmp_path / "out" / "report.json"

    captured: dict = {}

    class _FakeAnalyzer:
        def __init__(self, model_keys, face_extractor, threshold, device) -> None:
            captured["backend"] = face_extractor.backend
            captured["margin_ratio"] = face_extractor.margin_ratio
            captured["threshold"] = threshold

        def analyze_image(
            self,
            image,
            fallback_to_full_frame: bool = True,
            include_forensics: bool = True,
        ) -> ImageAnalysisResult:
            captured["fallback_to_full_frame"] = fallback_to_full_frame
            captured["include_forensics"] = include_forensics
            return _stub_image_result(fallback_to_full_frame, include_forensics)

    monkeypatch.setattr(analyze_media, "DeepfakeAnalyzer", _FakeAnalyzer)

    # Without --fallback-full-frame, fallback must stay False (fixed dead flag).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "analyze_media.py",
            str(img_path),
            "--backend",
            "haar",
            "--margin",
            "0.25",
            "--include-forensics",
            "--json-out",
            str(out_json),
        ],
    )
    analyze_media.main()

    assert captured["backend"] == "haar"
    assert captured["margin_ratio"] == 0.25
    assert captured["fallback_to_full_frame"] is False
    assert captured["include_forensics"] is True

    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["verdict"] == "Fake"
    assert "forensics" in payload["faces"][0]

    # Missing file and unsupported extension should raise clearly
    monkeypatch.setattr(sys, "argv", ["analyze_media.py", str(tmp_path / "missing.png")])
    with pytest.raises(FileNotFoundError):
        analyze_media.main()

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hi", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["analyze_media.py", str(bad_file)])
    with pytest.raises(ValueError, match="Unsupported file extension"):
        analyze_media.main()


def test_evaluate_benchmark_weights_and_roc_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "ds"
    (dataset_dir / "real").mkdir(parents=True)
    (dataset_dir / "fake").mkdir(parents=True)
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(dataset_dir / "real" / "r0.png")
    Image.new("RGB", (64, 64), color=(200, 210, 220)).save(dataset_dir / "fake" / "f0.png")
    out_dir = tmp_path / "reports"

    captured: dict = {}

    class _FakeAnalyzer:
        def __init__(self, model_keys, face_extractor, threshold, device, model_weights) -> None:
            captured["model_weights"] = model_weights
            captured["margin"] = face_extractor.margin_ratio
            captured["backend"] = face_extractor.backend
            self.detectors = {k: None for k in model_keys}

        def analyze_image(self, image, largest_only, fallback_to_full_frame, include_forensics):
            mean_brightness = float(image.getpixel((0, 0))[0])
            fake_p = 0.85 if mean_brightness > 100 else 0.15
            return ImageAnalysisResult(
                annotated_image=image,
                faces=[],
                used_full_frame_fallback=True,
                verdict="Fake" if fake_p >= 0.5 else "Real",
                fake_probability=fake_p,
                real_probability=round(1.0 - fake_p, 4),
                model_summaries={k: fake_p for k in self.detectors},
            )

    monkeypatch.setattr(evaluate_benchmark, "DeepfakeAnalyzer", _FakeAnalyzer)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_benchmark.py",
            str(dataset_dir),
            "--models",
            "community_vit",
            "siglip_v1",
            "--weights",
            "1.0",
            "2.0",
            "--margin",
            "0.2",
            "--backend",
            "haar",
            "--aggregation",
            "mean",
            "--output-dir",
            str(out_dir),
        ],
    )
    evaluate_benchmark.main()

    assert captured["model_weights"] == {"community_vit": 1.0, "siglip_v1": 2.0}
    assert captured["margin"] == 0.2
    assert captured["backend"] == "haar"

    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert "threshold_sweep" in report
    assert (out_dir / "roc_curve_community_vit.png").is_file()
    assert (out_dir / "roc_curve_siglip_v1.png").is_file()
    assert (out_dir / "roc_curve_ensemble.png").is_file()


def test_extract_faces_cli_image_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "face.png"
    Image.new("RGB", (100, 100), color=(90, 120, 150)).save(img_path)
    out_dir = tmp_path / "crops"

    class _FakeExtractor:
        def __init__(self, backend: str, margin_ratio: float) -> None:
            self.backend = backend
            self.margin_ratio = margin_ratio

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

        def detect_faces(self, image: Image.Image, largest_only: bool = False):
            box = FaceBox(x1=10, y1=10, x2=70, y2=70, confidence=0.95)
            return [DetectedFace(box=box, padded_box=box, crop=image.crop((10, 10, 70, 70)), backend="haar")]

    monkeypatch.setattr(extract_faces, "FaceExtractor", _FakeExtractor)
    monkeypatch.setattr(
        sys,
        "argv",
        ["extract_faces.py", str(img_path), "--output-dir", str(out_dir), "--backend", "haar"],
    )
    extract_faces.main()
    assert (out_dir / "face_face_0.png").is_file()

    bad_path = tmp_path / "invalid.csv"
    bad_path.write_text("a,b\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["extract_faces.py", str(bad_path)])
    with pytest.raises(ValueError, match="Unsupported file extension"):
        extract_faces.main()

