"""Core inference engine and Week 2 calibrated Track-Routed detector pipeline.

Implements lazy loading, caching, and batched scoring for the 4 shortlisted
Week 2 specialist models plus the locked Track-Routed photo and video
configurations for CPU (HuggingFace Spaces 16 GB RAM, 2 vCPU) and GPU hosts:

Models:
    - ``hamzenium``: ``hamzenium/ViT-Deepfake-Classifier`` (ViT-Base, 85.8M)
    - ``community_forensics``: ``buildborderless/CommunityForensics-DeepfakeDet-ViT`` (ViT-Small 384, 21.8M)
    - ``xade``: ``viktorahnstrom/xade-deepfake-detector`` (EfficientNet-B4 CNN, 18.5M)
    - ``gend_ff``: ``Ant-One/GenD_CLIP_L_14_FF`` (CLIP ViT-L/14 + linear probe, 304.0M)

Locked Video Sampling:
    ``DEFAULT_N_FRAMES = 16``, ``VIDEO_AGGREGATION = "mean"`` (no framerate toggle).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import gc
import importlib.util
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Literal, Sequence

import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from src.face_extractor import ExtractedFace, MediaPipeFaceExtractor, validate_video_upload

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

Modality = Literal["photo", "video"]
MultiFacePolicy = Literal["max", "mean", "primary"]

DEFAULT_N_FRAMES: int = 16
VIDEO_AGGREGATION: str = "mean"
DEFAULT_VIDEO_MAX_FACES_PER_FRAME: int = 3
DEFAULT_MULTI_FACE_POLICY: MultiFacePolicy = "max"
FACE_CONFIDENCE: float = 0.40
FACE_PADDING_RATIO: float = 0.25
FACE_OUTPUT_SIZE: tuple[int, int] = (224, 224)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing one shortlisted HuggingFace deepfake detector."""

    key: str
    repo_id: str
    display_name: str
    loader_kind: Literal["hf_softmax", "hf_sigmoid", "xade_effnet", "gend_clip"]
    params_m: float
    backbone: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "hamzenium": ModelSpec(
        key="hamzenium",
        repo_id="hamzenium/ViT-Deepfake-Classifier",
        display_name="ViT-Hamzenium",
        loader_kind="hf_softmax",
        params_m=85.8,
        backbone="ViT-Base (224x224)",
    ),
    "community_forensics": ModelSpec(
        key="community_forensics",
        repo_id="buildborderless/CommunityForensics-DeepfakeDet-ViT",
        display_name="CommunityForensics",
        loader_kind="hf_sigmoid",
        params_m=21.8,
        backbone="ViT-Small (384x384)",
    ),
    "xade": ModelSpec(
        key="xade",
        repo_id="viktorahnstrom/xade-deepfake-detector",
        display_name="XADE-EffNetB4",
        loader_kind="xade_effnet",
        params_m=18.5,
        backbone="EfficientNet-B4 (380x380)",
    ),
    "gend_ff": ModelSpec(
        key="gend_ff",
        repo_id="Ant-One/GenD_CLIP_L_14_FF",
        display_name="GenD-CLIP-FF",
        loader_kind="gend_clip",
        params_m=304.0,
        backbone="CLIP ViT-L/14 (224x224)",
    ),
}


@dataclass(frozen=True)
class RouteSpec:
    """Calibrated Week 2/3 routing definition with empirical 5% FNR/FPR safety bands."""

    modality: Modality
    route_key: str
    display_name: str
    models: tuple[str, ...]
    ensemble_name: str
    t_safe_real: float
    threshold: float
    t_safe_fake: float
    description: str


ROUTE_SPECS: dict[tuple[Modality, str], RouteSpec] = {
    # --- Photo Routes ---
    ("photo", "classic_gan"): RouteSpec(
        modality="photo",
        route_key="classic_gan",
        display_name="Classic AI / GAN Faces",
        models=("hamzenium", "community_forensics", "xade"),
        ensemble_name="Top-3 (Hamz+CF+XADE)",
        t_safe_real=0.5134,
        threshold=0.5904,
        t_safe_fake=0.5904,
        description="Optimized for StyleGAN / classic GAN human portraits (99.17% CV, 0.9997 AUC).",
    ),
    ("photo", "modern_genai"): RouteSpec(
        modality="photo",
        route_key="modern_genai",
        display_name="Modern Gen-AI Portrait",
        models=("hamzenium", "community_forensics", "xade"),
        ensemble_name="Top-3 (Hamz+CF+XADE)",
        t_safe_real=0.0338,
        threshold=0.0824,
        t_safe_fake=0.3438,
        description="Optimized for GPT-4o, FLUX, Midjourney, DALL-E 3 & Aurora portraits (81.00% CV, 0.8571 AUC).",
    ),
    ("photo", "face_swap"): RouteSpec(
        modality="photo",
        route_key="face_swap",
        display_name="Face-Swap Still",
        models=("hamzenium", "gend_ff"),
        ensemble_name="Pair (Hamz+GenD-FF)",
        t_safe_real=0.3766,
        threshold=0.4140,
        t_safe_fake=0.5466,
        description="Optimized for Celeb-DF / FaceSwap / Deepfakes still frames (91.00% CV, 0.9492 AUC).",
    ),
    ("photo", "auto"): RouteSpec(
        modality="photo",
        route_key="auto",
        display_name="Auto / Not Sure",
        models=("hamzenium", "community_forensics", "xade", "gend_ff"),
        ensemble_name="Top-4 (All 4 Models)",
        t_safe_real=0.1388,
        threshold=0.3355,
        t_safe_fake=0.4265,
        description="General photo ensemble across GAN, Gen-AI, wild web & face-swap tracks (82.97% CV, 0.9021 AUC).",
    ),
    # --- Video Routes (Fixed N_FRAMES=16, mean temporal aggregation, max per frame) ---
    ("video", "face_swap"): RouteSpec(
        modality="video",
        route_key="face_swap",
        display_name="Suspect Face-Swap",
        models=("hamzenium", "gend_ff"),
        ensemble_name="Pair (Hamz+GenD-FF)",
        t_safe_real=0.3901,
        threshold=0.4318,
        t_safe_fake=0.5942,
        description="Specialized for face-swapped videos such as Celeb-DF-v2 (89.00% CV, 0.9438 AUC).",
    ),
    ("video", "genai"): RouteSpec(
        modality="video",
        route_key="genai",
        display_name="Suspect Full AI-Generated",
        models=("community_forensics",),
        ensemble_name="CommunityForensics",
        t_safe_real=0.0284,
        threshold=0.0480,
        t_safe_fake=0.3042,
        description="Fast single-model specialist for 2025 Gen-AI videos like Veo3, Sora & Wan2.1 (84.00% CV, 0.9285 AUC).",
    ),
    ("video", "lip_sync"): RouteSpec(
        modality="video",
        route_key="lip_sync",
        display_name="Suspect Lip-Sync / Reenactment",
        models=("gend_ff",),
        ensemble_name="GenD-CLIP-FF",
        t_safe_real=0.3677,
        threshold=0.4508,
        t_safe_fake=0.4762,
        description="Specialized for Wav2Lip, Face2Face & NeuralTextures manipulations (92.00% CV, 0.9849 AUC).",
    ),
    ("video", "auto"): RouteSpec(
        modality="video",
        route_key="auto",
        display_name="Auto / Not Sure",
        models=("hamzenium", "community_forensics", "gend_ff"),
        ensemble_name="Lean-3 (Hamz+CF+GenD-FF)",
        t_safe_real=0.1780,
        threshold=0.2602,
        t_safe_fake=0.4094,
        description="Balanced all-track video ensemble dropping XADE for higher accuracy and speed (86.33% CV, 0.9158 AUC).",
    ),
}


def classify_score(p_fake: float, route: RouteSpec) -> tuple[str, str]:
    """Map an ensemble probability ``p_fake`` onto ``(4-class verdict, binary verdict)``."""
    if p_fake < route.t_safe_real:
        return "Real", "Real"
    if p_fake < route.threshold:
        return "Likely Real (Inspection Requested)", "Real"
    if p_fake < route.t_safe_fake:
        return "Likely Fake (Inspection Requested)", "Fake"
    return "Fake", "Fake"


@dataclass
class LoadedDetector:
    """Internal handle holding a loaded PyTorch model and preprocessor."""

    spec: ModelSpec
    device: str
    model: nn.Module
    processor: Any = None
    transform: Any = None
    fake_idx: int = 1
    class_names: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FacePrediction:
    """Per-face prediction record returned for photo or multi-face inspections."""

    face_index: int
    bbox: tuple[int, int, int, int]
    confidence: float
    frame_index: int | None
    timestamp_sec: float | None
    sharpness: float
    p_fake: float
    verdict: str
    binary_verdict: str
    model_scores: dict[str, float]


@dataclass
class DetectionResult:
    """Structured inference output from ``DeepfakeDetectorRouter``."""

    modality: Modality
    route: RouteSpec
    verdict: str
    binary_verdict: str
    p_fake: float | None
    threshold: float
    t_safe_real: float
    t_safe_fake: float
    num_faces_analyzed: int
    face_predictions: list[FacePrediction] = field(default_factory=list)
    model_scores: dict[str, float] = field(default_factory=dict)
    frame_timeline: list[dict[str, Any]] = field(default_factory=list)
    elapsed_sec: float = 0.0
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)


def resolve_device(device: str = "auto") -> str:
    """Resolve ``'auto'`` to ``'cuda'`` when available, otherwise ``'cpu'``."""
    norm = device.strip().lower()
    if norm == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if norm in ("cpu", "cuda") or norm.startswith("cuda:"):
        return norm
    raise ValueError(f"Unsupported device={device!r}; expected 'auto', 'cpu', or 'cuda'")


def _find_fake_label_index(id2label: dict[Any, str] | None, fallback_labels: Sequence[str] | None = None) -> int:
    """Identify which logit index corresponds to the Fake/Synthetic class."""
    label_map: dict[int, str] = {}
    if id2label:
        label_map = {int(k): str(v) for k, v in id2label.items()}
    elif fallback_labels:
        label_map = {i: str(lbl) for i, lbl in enumerate(fallback_labels)}

    fake_tokens = {"fake", "deepfake", "ai", "artificial", "manipulated", "synthetic"}
    real_tokens = {"real", "realism", "hum", "human", "authentic", "original"}

    for idx, label in sorted(label_map.items()):
        tokens = set(re.split(r"[^a-z0-9]+", label.lower()))
        if tokens & fake_tokens:
            return idx

    for idx, label in sorted(label_map.items()):
        tokens = set(re.split(r"[^a-z0-9]+", label.lower()))
        if tokens & real_tokens:
            # Binary fallback: opposite index of real
            other = [i for i in label_map if i != idx]
            if other:
                return other[0]

    raise ValueError(f"Could not infer fake class index from labels: {label_map}")


def _to_pil_rgb(item: np.ndarray | Image.Image) -> Image.Image:
    """Normalize an RGB numpy array or PIL image into an RGB PIL image."""
    if isinstance(item, Image.Image):
        return item.convert("RGB")
    if isinstance(item, np.ndarray):
        return Image.fromarray(np.ascontiguousarray(item, dtype=np.uint8)).convert("RGB")
    raise TypeError(f"Expected np.ndarray or PIL.Image, got {type(item).__name__}")


def _load_xade_effnet(spec: ModelSpec, device: str) -> LoadedDetector:
    """Load EfficientNet-B4 XADE checkpoint, stripping the ``model.`` state_dict prefix."""
    from huggingface_hub import hf_hub_download
    from torchvision import transforms
    from torchvision.models import efficientnet_b4

    ckpt_path = hf_hub_download(repo_id=spec.repo_id, filename="best_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = [str(c) for c in ckpt.get("class_names", ["fake", "real"])]

    model = efficientnet_b4(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.5, inplace=True),
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.4, inplace=True),
        nn.Linear(512, len(class_names)),
    )
    state_dict = ckpt.get("model_state_dict", ckpt)
    cleaned_sd = {k[6:] if k.startswith("model.") else k: v for k, v in state_dict.items()}
    model.load_state_dict(cleaned_sd)
    model = model.to(device).eval()

    fake_idx = _find_fake_label_index(None, fallback_labels=class_names)
    tfm = transforms.Compose(
        [
            transforms.Resize((380, 380)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return LoadedDetector(
        spec=spec,
        device=device,
        model=model,
        transform=tfm,
        fake_idx=fake_idx,
        class_names=class_names,
    )


def _load_hf_vit(spec: ModelSpec, device: str) -> LoadedDetector:
    """Load an AutoImageProcessor + AutoModelForImageClassification detector cleanly."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    processor = AutoImageProcessor.from_pretrained(spec.repo_id)
    model = AutoModelForImageClassification.from_pretrained(spec.repo_id).to(device).eval()

    num_labels = int(getattr(model.config, "num_labels", 2))
    id2label = getattr(model.config, "id2label", None)
    class_names = [str(id2label[i]) for i in sorted(id2label)] if id2label else []

    if spec.loader_kind == "hf_sigmoid" or num_labels == 1:
        fake_idx = 0
    else:
        fake_idx = _find_fake_label_index(id2label)

    return LoadedDetector(
        spec=spec,
        device=device,
        model=model,
        processor=processor,
        fake_idx=fake_idx,
        class_names=class_names,
    )


def _resolve_gend_files(repo_id: str) -> tuple[Path, Path, Path]:
    """Locate cached GenD_CLIP_L_14_FF snapshot files or download with XetHub disabled."""
    hub_root = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--{repo_id.replace('/', '--')}"
        / "snapshots"
    )
    if hub_root.is_dir():
        snap_dirs = sorted(
            p
            for p in hub_root.iterdir()
            if p.is_dir()
            and (p / "modeling_gend.py").is_file()
            and (p / "config.json").is_file()
            and (p / "model.safetensors").is_file()
        )
        if snap_dirs:
            snap = snap_dirs[-1]
            return snap / "modeling_gend.py", snap / "config.json", snap / "model.safetensors"

    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    mod_path = Path(hf_hub_download(repo_id, "modeling_gend.py"))
    cfg_path = Path(hf_hub_download(repo_id, "config.json"))
    wt_path = Path(hf_hub_download(repo_id, "model.safetensors"))
    return mod_path, cfg_path, wt_path


def _load_gend_clip(spec: ModelSpec, device: str) -> LoadedDetector:
    """Load GenD_CLIP_L_14_FF via GenD(cfg) + safetensors load_file (avoids meta-device error)."""
    from safetensors.torch import load_file

    mod_path, cfg_path, wt_path = _resolve_gend_files(spec.repo_id)
    module_name = f"_gend_dynamic_{spec.key}"
    spec_mod = importlib.util.spec_from_file_location(module_name, str(mod_path))
    if spec_mod is None or spec_mod.loader is None:
        raise RuntimeError(f"Failed to import modeling_gend module from {mod_path}")
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    cfg = mod.GenDConfig.from_pretrained(str(cfg_path))
    model = mod.GenD(cfg)
    model.load_state_dict(load_file(str(wt_path)), strict=True)
    model = model.to(device).eval()

    return LoadedDetector(
        spec=spec,
        device=device,
        model=model,
        fake_idx=1,
        class_names=["Real", "Fake"],
    )


def load_detector(model_key: str, device: str = "cpu") -> LoadedDetector:
    """Instantiate one finalist detector by canonical key onto ``device``."""
    if model_key not in MODEL_SPECS:
        raise KeyError(f"Unknown model_key={model_key!r}; valid keys: {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[model_key]
    if spec.loader_kind == "xade_effnet":
        return _load_xade_effnet(spec, device)
    if spec.loader_kind in ("hf_softmax", "hf_sigmoid"):
        return _load_hf_vit(spec, device)
    if spec.loader_kind == "gend_clip":
        return _load_gend_clip(spec, device)
    raise ValueError(f"Unhandled loader_kind={spec.loader_kind!r}")


def score_loaded_detector(
    detector: LoadedDetector,
    crops: Sequence[np.ndarray | Image.Image],
    batch_size: int = 32,
) -> np.ndarray:
    """Score RGB face crops with an already-loaded ``LoadedDetector`` and return ``P(Fake)``."""
    if not crops:
        return np.empty(0, dtype=np.float64)

    pil_list = [_to_pil_rgb(item) for item in crops]
    kind = detector.spec.loader_kind
    probs: list[float] = []

    with torch.no_grad():
        for i in range(0, len(pil_list), batch_size):
            batch = pil_list[i : i + batch_size]
            if kind == "xade_effnet":
                x = torch.stack([detector.transform(im) for im in batch]).to(detector.device)
                logits = detector.model(x)
                p_batch = torch.softmax(logits, dim=-1)[:, detector.fake_idx]
            elif kind == "hf_sigmoid":
                inputs = detector.processor(images=batch, return_tensors="pt").to(detector.device)
                logits = detector.model(**inputs).logits[:, 0]
                p_batch = torch.sigmoid(logits)
            elif kind == "hf_softmax":
                inputs = detector.processor(images=batch, return_tensors="pt").to(detector.device)
                logits = detector.model(**inputs).logits
                p_batch = torch.softmax(logits, dim=-1)[:, detector.fake_idx]
            elif kind == "gend_clip":
                x = torch.stack([detector.model.feature_extractor.preprocess(im) for im in batch]).to(detector.device)
                logits = detector.model(x)
                p_batch = torch.softmax(logits, dim=-1)[:, detector.fake_idx]
            else:
                raise ValueError(f"Unsupported loader_kind={kind!r}")

            probs.extend(p_batch.detach().cpu().numpy().tolist())

    return np.asarray(probs, dtype=np.float64)


class DeepfakeDetectorRouter:
    """Lazy-loading multi-model inference & Week 2 Track-Routed detection pipeline."""

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 32,
        num_threads: int | None = None,
        keep_models_cached: bool = True,
        extractor_factory: Callable[[], MediaPipeFaceExtractor] | None = None,
        loader_fn: Callable[[str, str], LoadedDetector] | None = None,
        scorer_fn: Callable[[LoadedDetector, Sequence[np.ndarray | Image.Image], int], np.ndarray] | None = None,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.device = resolve_device(device)
        self.batch_size = int(batch_size)
        self.keep_models_cached = bool(keep_models_cached)

        if num_threads is not None:
            if num_threads <= 0:
                raise ValueError(f"num_threads must be positive, got {num_threads}")
            if self.device == "cpu":
                torch.set_num_threads(int(num_threads))

        self._extractor_factory = extractor_factory or (
            lambda: MediaPipeFaceExtractor(
                min_detection_confidence=FACE_CONFIDENCE,
                padding_ratio=FACE_PADDING_RATIO,
                output_size=FACE_OUTPUT_SIZE,
            )
        )
        self._loader_fn = loader_fn or load_detector
        self._scorer_fn = scorer_fn or score_loaded_detector
        self._load_lock = threading.Lock()
        self._models: dict[str, LoadedDetector] = {}
        self._extractor: MediaPipeFaceExtractor | None = None

    def __enter__(self) -> DeepfakeDetectorRouter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release cached MediaPipe resources and loaded PyTorch models."""
        if self._extractor is not None:
            self._extractor.close()
            self._extractor = None
        self.clear_cache()

    def _get_extractor(self) -> MediaPipeFaceExtractor:
        if self._extractor is None:
            with self._load_lock:
                if self._extractor is None:
                    self._extractor = self._extractor_factory()
        return self._extractor

    @staticmethod
    def get_route(modality: Modality, route_key: str = "auto") -> RouteSpec:
        """Look up a locked Week 2 ``RouteSpec`` by ``(modality, route_key)``."""
        key = (modality, route_key)
        if key not in ROUTE_SPECS:
            valid = [rk for (m, rk) in ROUTE_SPECS if m == modality]
            raise ValueError(f"Unknown route_key={route_key!r} for modality={modality!r}; valid={valid}")
        return ROUTE_SPECS[key]

    @staticmethod
    def list_routes(modality: Modality | None = None) -> list[RouteSpec]:
        """List configured routes, optionally filtered by ``'photo'`` or ``'video'``."""
        return [spec for (m, _), spec in ROUTE_SPECS.items() if modality is None or m == modality]

    def get_model(self, model_key: str) -> LoadedDetector:
        """Thread-safely load (or return cached) detector weights for ``model_key``."""
        if model_key in self._models:
            return self._models[model_key]
        with self._load_lock:
            if model_key in self._models:
                return self._models[model_key]
            loaded = self._loader_fn(model_key, self.device)
            if self.keep_models_cached:
                self._models[model_key] = loaded
            return loaded

    def warmup(
        self,
        model_keys: Sequence[str] | None = None,
        stop_event: threading.Event | None = None,
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> list[str]:
        """Pre-load MediaPipe and cached detector models with a single dummy forward pass."""
        keys = list(dict.fromkeys(model_keys or ("hamzenium", "community_forensics", "xade", "gend_ff")))
        total = len(keys)
        dummy_crop = np.full((*FACE_OUTPUT_SIZE, 3), 128, dtype=np.uint8)

        if progress_callback is not None:
            progress_callback(0, total, "MediaPipe face detector")
        extractor = self._get_extractor()
        extractor.extract_from_rgb(dummy_crop)

        if not self.keep_models_cached:
            return []

        warmed: list[str] = []
        for idx, m_key in enumerate(keys):
            if stop_event is not None and stop_event.is_set():
                break
            if progress_callback is not None:
                display = MODEL_SPECS[m_key].display_name if m_key in MODEL_SPECS else m_key
                progress_callback(idx, total, display)
            loaded = self.get_model(m_key)
            self._scorer_fn(loaded, [dummy_crop], 1)
            warmed.append(m_key)
            if progress_callback is not None:
                display = MODEL_SPECS[m_key].display_name if m_key in MODEL_SPECS else m_key
                progress_callback(idx + 1, total, display)
        return warmed

    def unload_model(self, model_key: str) -> None:
        """Evict one model from the in-memory cache and trigger garbage collection."""
        with self._load_lock:
            if model_key in self._models:
                del self._models[model_key]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def clear_cache(self) -> None:
        """Unload all cached models from RAM/VRAM."""
        with self._load_lock:
            self._models.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def score_crops(
        self,
        crops: Sequence[np.ndarray | Image.Image],
        model_keys: Sequence[str],
        progress_callback: Callable[[int, int, str], None] | None = None,
    ) -> dict[str, np.ndarray]:
        """Score RGB face crops across each model key cleanly and return ``P(Fake)`` arrays."""
        unique_keys = list(dict.fromkeys(model_keys))
        total = len(unique_keys)
        scores: dict[str, np.ndarray] = {}
        for idx, m_key in enumerate(unique_keys):
            display = MODEL_SPECS[m_key].display_name if m_key in MODEL_SPECS else m_key
            if progress_callback is not None:
                progress_callback(idx, total, f"Running {display} ({idx + 1}/{total})...")
            loaded = self.get_model(m_key)
            try:
                arr = self._scorer_fn(loaded, crops, self.batch_size)
                scores[m_key] = np.asarray(arr, dtype=np.float64)
            finally:
                if not self.keep_models_cached:
                    del loaded
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if progress_callback is not None:
                progress_callback(idx + 1, total, f"Completed {display} ({idx + 1}/{total})")
        return scores

    def _extract_photo_faces(self, image_input: str | Path | Image.Image | np.ndarray) -> list[ExtractedFace]:
        extractor = self._get_extractor()
        if isinstance(image_input, (str, Path)):
            return extractor.extract_from_image(image_input)
        if isinstance(image_input, Image.Image):
            rgb = np.ascontiguousarray(np.asarray(image_input.convert("RGB"), dtype=np.uint8))
            return extractor.extract_from_rgb(rgb)
        if isinstance(image_input, np.ndarray):
            return extractor.extract_from_rgb(image_input)
        raise TypeError(
            "image_input must be str, Path, PIL.Image.Image, or RGB np.ndarray; "
            f"got {type(image_input).__name__}"
        )

    def predict_photo(
        self,
        image_input: str | Path | Image.Image | np.ndarray,
        route_key: str = "auto",
        multi_face_policy: MultiFacePolicy = DEFAULT_MULTI_FACE_POLICY,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> DetectionResult:
        """Run Track-Routed detection on a single uploaded photo with Option B verdicts."""
        t0 = time.perf_counter()
        route = self.get_route("photo", route_key)
        if progress_callback is not None:
            progress_callback(0.10, "Detecting faces in photo...")
        faces = self._extract_photo_faces(image_input)
        if not faces:
            return DetectionResult(
                modality="photo",
                route=route,
                verdict="No Face Detected",
                binary_verdict="No Face Detected",
                p_fake=None,
                threshold=route.threshold,
                t_safe_real=route.t_safe_real,
                t_safe_fake=route.t_safe_fake,
                num_faces_analyzed=0,
                elapsed_sec=round(time.perf_counter() - t0, 4),
                device=self.device,
                metadata={"multi_face_policy": multi_face_policy},
            )

        crops = [face.crop_rgb for face in faces]
        raw_scores = self.score_crops(
            crops,
            route.models,
            progress_callback=(
                lambda done_n, tot_n, msg: progress_callback(
                    0.20 + 0.45 * (done_n / max(tot_n, 1)), msg
                )
            )
            if progress_callback is not None
            else None,
        )

        face_preds: list[FacePrediction] = []
        for idx, face in enumerate(faces):
            per_model = {m_key: float(raw_scores[m_key][idx]) for m_key in route.models}
            face_prob = float(np.mean(list(per_model.values())))
            verdict_i, bin_verdict_i = classify_score(face_prob, route)
            face_preds.append(
                FacePrediction(
                    face_index=idx,
                    bbox=face.bbox,
                    confidence=float(face.confidence),
                    frame_index=face.frame_index,
                    timestamp_sec=face.timestamp_sec,
                    sharpness=float(face.sharpness),
                    p_fake=face_prob,
                    verdict=verdict_i,
                    binary_verdict=bin_verdict_i,
                    model_scores=per_model,
                )
            )

        if multi_face_policy == "max":
            overall_p = max(face_preds, key=lambda fp: fp.p_fake).p_fake
        elif multi_face_policy == "mean":
            overall_p = float(np.mean([fp.p_fake for fp in face_preds]))
        elif multi_face_policy == "primary":
            chosen = max(
                face_preds,
                key=lambda fp: (fp.bbox[2] - fp.bbox[0]) * (fp.bbox[3] - fp.bbox[1]),
            )
            overall_p = chosen.p_fake
        else:
            raise ValueError(f"Unsupported multi_face_policy={multi_face_policy!r}")

        verdict, bin_verdict = classify_score(overall_p, route)
        agg_model_scores = {
            m_key: float(np.mean([fp.model_scores[m_key] for fp in face_preds]))
            for m_key in route.models
        }
        return DetectionResult(
            modality="photo",
            route=route,
            verdict=verdict,
            binary_verdict=bin_verdict,
            p_fake=overall_p,
            threshold=route.threshold,
            t_safe_real=route.t_safe_real,
            t_safe_fake=route.t_safe_fake,
            num_faces_analyzed=len(face_preds),
            face_predictions=face_preds,
            model_scores=agg_model_scores,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            device=self.device,
            metadata={"multi_face_policy": multi_face_policy},
        )

    def predict_video(
        self,
        video_path: str | Path,
        route_key: str = "auto",
        max_faces_per_frame: int = DEFAULT_VIDEO_MAX_FACES_PER_FRAME,
        enforce_upload_limits: bool = True,
        progress_callback: Callable[[float, str], None] | None = None,
    ) -> DetectionResult:
        """Run Track-Routed detection on a short ``.mp4`` video.

        Uses fixed ``N_FRAMES = 16``, keeps up to ``max_faces_per_frame = 3`` faces per
        frame, takes ``max`` fake score across faces inside each frame, and computes
        temporal ``mean`` across sampled frames.
        """
        t0 = time.perf_counter()
        route = self.get_route("video", route_key)
        if progress_callback is not None:
            progress_callback(0.08, "Validating .mp4 format, size & duration...")
        upload_info = validate_video_upload(video_path) if enforce_upload_limits else {}

        if progress_callback is not None:
            progress_callback(0.16, f"Extracting faces across {DEFAULT_N_FRAMES} frames...")
        extractor = self._get_extractor()
        extraction = extractor.extract_from_video(
            video_path,
            num_frames=DEFAULT_N_FRAMES,
            max_faces_per_frame=max_faces_per_frame,
        )
        faces = sorted(
            extraction["faces"],
            key=lambda f: f.frame_index if f.frame_index is not None else 0,
        )
        if not faces:
            return DetectionResult(
                modality="video",
                route=route,
                verdict="No Face Detected",
                binary_verdict="No Face Detected",
                p_fake=None,
                threshold=route.threshold,
                t_safe_real=route.t_safe_real,
                t_safe_fake=route.t_safe_fake,
                num_faces_analyzed=0,
                elapsed_sec=round(time.perf_counter() - t0, 4),
                device=self.device,
                metadata={
                    "n_frames_target": DEFAULT_N_FRAMES,
                    "aggregation": VIDEO_AGGREGATION,
                    "frame_face_fusion": "max",
                    "max_faces_per_frame": max_faces_per_frame,
                    "sampled_frames": extraction.get("sampled_frames", 0),
                    "total_frames": extraction.get("total_frames", 0),
                    "fps": extraction.get("fps", 0.0),
                    **upload_info,
                },
            )

        crops = [face.crop_rgb for face in faces]
        raw_scores = self.score_crops(
            crops,
            route.models,
            progress_callback=(
                lambda done_n, tot_n, msg: progress_callback(
                    0.20 + 0.45 * (done_n / max(tot_n, 1)), msg
                )
            )
            if progress_callback is not None
            else None,
        )

        face_preds: list[FacePrediction] = []
        by_frame: dict[int, list[FacePrediction]] = {}
        for idx, face in enumerate(faces):
            per_model = {m_key: float(raw_scores[m_key][idx]) for m_key in route.models}
            face_prob = float(np.mean(list(per_model.values())))
            verdict_i, bin_verdict_i = classify_score(face_prob, route)
            fp = FacePrediction(
                face_index=idx,
                bbox=face.bbox,
                confidence=float(face.confidence),
                frame_index=face.frame_index,
                timestamp_sec=face.timestamp_sec,
                sharpness=float(face.sharpness),
                p_fake=face_prob,
                verdict=verdict_i,
                binary_verdict=bin_verdict_i,
                model_scores=per_model,
            )
            face_preds.append(fp)
            f_key = int(face.frame_index) if face.frame_index is not None else idx
            by_frame.setdefault(f_key, []).append(fp)

        # Per-frame multi-face fusion = max across up to 3 detected faces in the frame
        timeline: list[dict[str, Any]] = []
        for f_key in sorted(by_frame):
            frame_faces = by_frame[f_key]
            top_face = max(frame_faces, key=lambda fp: fp.p_fake)
            timeline.append(
                {
                    "crop_index": top_face.face_index,
                    "frame_index": top_face.frame_index,
                    "timestamp_sec": top_face.timestamp_sec,
                    "num_faces": len(frame_faces),
                    "confidence": top_face.confidence,
                    "sharpness": top_face.sharpness,
                    "bbox": top_face.bbox,
                    "p_fake": top_face.p_fake,
                    "verdict": top_face.verdict,
                    "binary_verdict": top_face.binary_verdict,
                    "model_scores": top_face.model_scores,
                }
            )

        # Locked temporal aggregation: mean over sampled frame scores (N_FRAMES = 16)
        overall_p = float(np.mean([row["p_fake"] for row in timeline]))
        verdict, bin_verdict = classify_score(overall_p, route)
        agg_model_scores = {
            m_key: float(np.mean([row["model_scores"][m_key] for row in timeline]))
            for m_key in route.models
        }
        return DetectionResult(
            modality="video",
            route=route,
            verdict=verdict,
            binary_verdict=bin_verdict,
            p_fake=overall_p,
            threshold=route.threshold,
            t_safe_real=route.t_safe_real,
            t_safe_fake=route.t_safe_fake,
            num_faces_analyzed=len(face_preds),
            face_predictions=face_preds,
            model_scores=agg_model_scores,
            frame_timeline=timeline,
            elapsed_sec=round(time.perf_counter() - t0, 4),
            device=self.device,
            metadata={
                "n_frames_target": DEFAULT_N_FRAMES,
                "aggregation": VIDEO_AGGREGATION,
                "frame_face_fusion": "max",
                "max_faces_per_frame": max_faces_per_frame,
                "sampled_frames": extraction.get("sampled_frames", 0),
                "total_frames": extraction.get("total_frames", 0),
                "fps": extraction.get("fps", 0.0),
                **upload_info,
            },
        )
