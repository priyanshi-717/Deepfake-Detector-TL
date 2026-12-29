"""Week 3B detectors. Models are loaded lazily and may be shared via ModelPool."""
from __future__ import annotations

import gc
import math
import os
import re
from threading import RLock
from typing import Any, Callable
from PIL import Image

from .detector_config import ENSEMBLE_WEIGHTS, INVERT_VIT_V2, ensemble_fake_prob, ensemble_verdict

MODEL_REGISTRY = {
    "tamarillo-small": {"repo_id": "Tamarillo/ai-image-forensics-guard-small", "name": "Tamarillo Small", "legacy": False},
    "siglip2": {"repo_id": "prithivMLmods/Deepfake-Detect-Siglip2", "name": "SigLIP2", "legacy": False},
    "vit-v2": {"repo_id": "prithivMLmods/Deep-Fake-Detector-v2-Model", "name": "ViT-v2 (Corrected)", "legacy": False},
    "vit-dima": {"repo_id": "dima806/deepfake_vs_real_image_detection", "name": "ViT-Dima", "legacy": True},
    "ateeqq-ai": {"repo_id": "Ateeqq/ai-vs-human-image-detector", "name": "Ateeqq AI", "legacy": True},
}
RECOMMENDED_PADDING = {"tamarillo-small": 0.40, "siglip2": 0.10, "vit-v2": 0.10}
PRODUCTION_MODELS = tuple(RECOMMENDED_PADDING)

_FAKE_WORDS = {"fake", "deepfake", "artificial", "ai", "spoof", "manipulated", "synthetic"}
_REAL_WORDS = {"real", "realism", "authentic", "human", "hum", "original"}


def _log_memory(stage: str) -> None:
    """Emit RSS memory usage to server logs when psutil is available."""
    try:
        import psutil
        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        print(f"[RAM] {stage}: {rss_mb:.1f} MB", flush=True)
    except Exception:
        pass


def _raw_fake_index(model_key: str, id2label: dict) -> int:
    """Resolve the same raw logit index used in the original benchmark."""
    labels = {int(k): str(v) for k, v in id2label.items()}
    if set(labels) != {0, 1}:
        raise ValueError(f"Expected two classes, got {labels}")
    fake, real = [], []
    for idx, label in labels.items():
        words = set(re.findall(r"[a-z0-9]+", label.lower()))
        f, r = bool(words & _FAKE_WORDS), bool(words & _REAL_WORDS)
        if f == r:
            raise ValueError(f"Ambiguous model label: {label!r}")
        (fake if f else real).append(idx)
    if len(fake) != 1 or len(real) != 1:
        raise ValueError(f"Invalid binary mapping: {labels}")
    if model_key == "vit-v2" and fake[0] != 1:
        raise ValueError("ViT-v2 config differs from the calibrated checkpoint; verify its labels before proceeding.")
    return fake[0]


def display_fake_prob(model_key: str, raw_fake_prob: float) -> float:
    """Correct a benchmark-format raw score for standalone/display use only."""
    p = float(raw_fake_prob)
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError(f"Invalid probability: {p}")
    return 1.0 - p if model_key == "vit-v2" else p


class DeepfakeDetector:
    """A single HF image classifier. Default prediction fixes ViT-v2 for display.

    Pass apply_inversion=False for ensemble inputs: ViT-v2 fake_prob is then
    softmax index 1, matching the original uncorrected benchmark CSV.
    detector_config.ensemble_fake_prob applies the correction itself.
    """

    def __init__(self, model_key: str = "siglip2", device: str = "cpu"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_key}")
        if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
            raise ValueError(f"Unavailable device: {device}")
        self.device = device
        self.model_key = model_key
        spec = MODEL_REGISTRY[model_key]
        self.model_name = spec["name"]
        repo = spec["repo_id"]
        self.processor = AutoImageProcessor.from_pretrained(repo, trust_remote_code=False)
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, trust_remote_code=False, use_safetensors=True,
            torch_dtype=torch.float32 if device == "cpu" else torch.float16,
        ).to(device).eval()
        self.fake_idx = _raw_fake_index(model_key, self.model.config.id2label)

    def predict_face(self, face_image: Image.Image, apply_inversion: bool = True) -> dict[str, Any]:
        import torch

        if self.model is None or self.processor is None:
            raise RuntimeError("Detector has been released.")
        inputs = self.processor(images=face_image.convert("RGB"), return_tensors="pt")
        inputs = {k: (v.to(self.device, dtype=next(self.model.parameters()).dtype)
                      if v.is_floating_point() else v.to(self.device))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            logits = self.model(**inputs).logits
            if tuple(logits.shape) != (1, 2):
                raise ValueError(f"Unexpected logits shape: {tuple(logits.shape)}")
            raw = float(torch.softmax(logits.float(), dim=-1)[0, self.fake_idx].item())
        p = display_fake_prob(self.model_key, raw) if apply_inversion else raw
        return {
            "label": "Fake" if p >= 0.5 else "Real",
            "confidence": max(p, 1.0 - p), "fake_prob": p, "real_prob": 1.0 - p,
            "model_key": self.model_key, "model_name": self.model_name,
            "raw_fake_prob": raw, "inversion_applied": self.model_key == "vit-v2" and apply_inversion,
        }

    def close(self) -> None:
        """Drop weights and processor references (pool calls gc after eviction)."""
        self.model = None
        self.processor = None


class LazyDetector:
    """Lightweight video-compatible proxy; never retains actual model weights."""
    def __init__(self, pool: ModelPool, model_key: str):
        self._pool = pool
        self.model_key = model_key
        self.model_name = MODEL_REGISTRY[model_key]["name"]
        self.device = pool.device

    def predict_face(self, face_image: Image.Image, apply_inversion: bool = True) -> dict:
        return self._pool.predict(self.model_key, face_image, apply_inversion)


class ModelPool:
    """Thread-safe one-model resource. Evict old weights BEFORE loading new ones."""
    def __init__(self, device: str = "cpu", factory: Callable = DeepfakeDetector):
        self.device = device
        self._factory = factory
        self._lock = RLock()
        self._key: str | None = None
        self._detector = None
        self._proxies: dict[str, LazyDetector] = {}

    def loader(self, model_key: str) -> LazyDetector:
        if model_key not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model: {model_key}")
        with self._lock:
            if model_key not in self._proxies:
                self._proxies[model_key] = LazyDetector(self, model_key)
            return self._proxies[model_key]

    def release(self) -> None:
        with self._lock:
            had_detector = self._detector is not None
            if had_detector:
                _log_memory(f"Before evicting {self._key}")
                self._detector.close()
            self._detector = None
            self._key = None
            gc.collect()
            if self.device == "cuda":
                import torch
                torch.cuda.empty_cache()
            if had_detector:
                _log_memory("After eviction")

    def predict(self, model_key: str, image: Image.Image, apply_inversion: bool = True) -> dict:
        with self._lock:
            if self._key != model_key:
                self.release()
                self._detector = self._factory(model_key=model_key, device=self.device)
                self._key = model_key
                _log_memory(f"After loading {model_key}")
            result = self._detector.predict_face(image, apply_inversion=apply_inversion)
            _log_memory(f"After inference {model_key}")
            return result


class NoFaceError(ValueError):
    """No suitable face was detected at the required scale."""


def extract_image_faces(image: Image.Image, extractor: Any, padding: float, min_confidence: float) -> list[dict]:
    """Adapter for FaceExtractor returning dicts with crop, confidence, and bbox."""
    import numpy as np

    method = getattr(extractor, "extract_faces_from_image", None)
    if method is None:
        method = getattr(extractor, "extract_faces", None)
    if method is None:
        raise TypeError("FaceExtractor must expose extract_faces_from_image or extract_faces.")
    payload = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else image
    faces = method(payload, padding=padding)
    if isinstance(faces, tuple):
        faces = faces[0]
    if isinstance(faces, dict):
        faces = faces["faces"]
    if faces is None:
        return []
    valid = []
    for f in faces:
        conf = float(f["confidence"])
        crop = f["crop"]
        if conf < min_confidence:
            continue
        if isinstance(crop, np.ndarray):
            crop = Image.fromarray(crop)
        if not isinstance(crop, Image.Image):
            continue
        valid.append({**f, "crop": crop, "confidence": conf})
    return sorted(valid, key=lambda f: f["confidence"], reverse=True)


def _iou(a: Any, b: Any) -> float:
    x1, y1, x2, y2 = map(float, a)
    u1, v1, u2, v2 = map(float, b)
    intersection = max(0.0, min(x2, u2) - max(x1, u1)) * max(0.0, min(y2, v2) - max(y1, v1))
    union = max(0.0, x2 - x1) * max(0.0, y2 - y1) + max(0.0, u2 - u1) * max(0.0, v2 - v1) - intersection
    return intersection / union if union else 0.0


def run_calibrated_ensemble(
    image_pil: Image.Image, extractor: Any, min_confidence: float = 0.5,
    detector_loader: Callable[[str], Any] | None = None, low_ram: bool = True,
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Score the same primary face at two scales, sequentially."""
    if not INVERT_VIT_V2:
        raise ValueError("This raw-score pipeline requires INVERT_VIT_V2=True in detector_config.py.")
    if set(ENSEMBLE_WEIGHTS) != set(PRODUCTION_MODELS):
        raise ValueError("Unexpected calibration model keys.")
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1].")

    if progress_callback:
        progress_callback("Detecting face and preparing wide (0.40) & tight (0.10) crops…")

    rgb = image_pil.convert("RGB")
    tight_faces = extract_image_faces(rgb, extractor, 0.10, min_confidence)
    wide_faces = extract_image_faces(rgb, extractor, 0.40, min_confidence)
    if not tight_faces or not wide_faces:
        raise NoFaceError("No qualifying face detected at both crop scales.")
    tight = tight_faces[0]
    wide = max(wide_faces, key=lambda f: _iou(tight["bbox"], f["bbox"]))
    if _iou(tight["bbox"], wide["bbox"]) < 0.20:
        raise NoFaceError("Could not match the primary face across crop scales.")

    tight_crop, wide_crop = tight["crop"], wide["crop"]
    raw_probs, per_model = {}, {}
    pool = ModelPool() if detector_loader is None else None
    loader = pool.loader if pool else detector_loader
    total_models = len(PRODUCTION_MODELS)

    try:
        for idx, key in enumerate(PRODUCTION_MODELS, start=1):
            if progress_callback:
                progress_callback(f"Running {MODEL_REGISTRY[key]['name']} ({idx}/{total_models})…")
            detector = loader(key)
            try:
                prediction = detector.predict_face(
                    wide_crop if key == "tamarillo-small" else tight_crop,
                    apply_inversion=False,
                )
                raw = float(prediction["fake_prob"])
                if prediction.get("inversion_applied", False) or (
                    "raw_fake_prob" in prediction and
                    not math.isclose(raw, float(prediction["raw_fake_prob"]), abs_tol=1e-12)
                ):
                    raise RuntimeError(f"{key} returned an inverted or transformed score to the raw ensemble path.")
                displayed = display_fake_prob(key, raw)
                raw_probs[key] = raw
                per_model[key] = {
                    "raw_fake_prob": raw, "fake_prob": displayed, "real_prob": 1.0 - displayed,
                    "label": "Fake" if displayed >= 0.5 else "Real",
                    "padding": RECOMMENDED_PADDING[key],
                    "inversion_applied": key == "vit-v2",
                }
            finally:
                del detector
                if low_ram:
                    gc.collect()

        if progress_callback:
            progress_callback("Combining specialist predictions…")

        p = float(ensemble_fake_prob(raw_probs))
        warning = None
        if raw_probs["tamarillo-small"] <= 0.20 and raw_probs["siglip2"] >= 0.80:
            warning = (
                "Strong specialist disagreement: Tamarillo favors Real while SigLIP2 favors Fake. "
                "Mobile/social-media compression or domain shift may contribute to this gap. "
                "Review the alternative Tamarillo-only score below and inspect manually."
            )
        return {
            "calibrated_fake_prob": p, "fake_prob": p, "real_prob": 1.0 - p,
            "verdict": ensemble_verdict(p), "raw_probs": raw_probs,
            "per_model": per_model, "wide_crop_040": wide_crop, "tight_crop_010": tight_crop,
            "disagreement_warning": warning,
            "selected_face": {"bbox": tight["bbox"], "confidence": tight["confidence"]},
            "num_faces_detected": len(tight_faces),
        }
    finally:
        if pool is not None:
            pool.release()