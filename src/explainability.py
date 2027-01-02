"""Human-intuitive visual and structured explainability for deepfake predictions.

Combines clear visual and statistical forensic cues without cryptic 2D FFT plots:
- Color-coded multi-face bounding boxes with calibrated 4-tier verdict badges
- Transparent facial sensitivity overlays highlighting only strong focus regions
- Spatial High-Pass Forensic Residual highlighting skin smoothing, compression
  blocks, and lip-sync/blending edges directly over the face geometry
- Facial region focus breakdown (Eyes & Forehead, Nose & Cheeks, Mouth & Jawline,
  Outer Edge) with automatic background-drift caution flags
- Per-model "Jury Vote" consensus vs. disagreement analysis + crop clarity score
- Plain-English verdict summary + video frame-by-frame timeline support
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from src.detector import (
    MODEL_SPECS,
    DeepfakeDetectorRouter,
    DetectionResult,
    FacePrediction,
    LoadedDetector,
    classify_score,
)
from src.face_extractor import _to_contiguous_uint8_rgb, compute_laplacian_sharpness

ZONE_ORDER: tuple[str, ...] = (
    "Eyes & Forehead",
    "Nose & Cheeks",
    "Mouth & Jawline",
    "Outer Edge / Background",
)


@dataclass
class FaceExplanation:
    """Visual and plain-English explanation for one photo or suspicious video frame."""

    annotated_rgb: np.ndarray
    crop_rgb: np.ndarray
    cam_map: np.ndarray
    cam_overlay_rgb: np.ndarray
    residual_map: np.ndarray
    residual_rgb: np.ndarray
    per_model_cams: dict[str, np.ndarray] = field(default_factory=dict)
    zone_shares: dict[str, float] = field(default_factory=dict)
    model_jury: list[dict[str, Any]] = field(default_factory=list)
    clarity_score: float = 0.0
    clarity_label: str = ""
    consensus_label: str = ""
    focus_status: str = ""
    summary: str = ""
    target_face: FacePrediction | None = None
    frame_index: int | None = None
    timestamp_sec: float | None = None
    sampled_frame_previews: list[dict[str, Any]] = field(default_factory=list)


def _resolve_transformer_layers(root: nn.Module) -> nn.ModuleList:
    """Locate transformer block sequence across transformers 4.x/5.x and timm ViT layouts."""
    candidates: list[nn.Module] = [root]
    for attr in ("vit", "vision_model", "model", "backbone"):
        sub = getattr(root, attr, None)
        if isinstance(sub, nn.Module):
            candidates.append(sub)
    fe = getattr(root, "feature_extractor", None)
    if isinstance(fe, nn.Module):
        candidates.append(fe)
        vm = getattr(fe, "vision_model", None)
        if isinstance(vm, nn.Module):
            candidates.append(vm)

    seen_ids: set[int] = set()
    for mod in candidates:
        if id(mod) in seen_ids:
            continue
        seen_ids.add(id(mod))
        # Direct block lists (transformers >=5.x ViTModel.layers, timm .blocks)
        for attr in ("layers", "blocks", "layer"):
            blocks = getattr(mod, attr, None)
            if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
                return blocks
        # Nested encoder block lists (transformers 4.x ViTModel.encoder.layer & CLIP .encoder.layers)
        encoder = getattr(mod, "encoder", None)
        if isinstance(encoder, nn.Module):
            for attr in ("layer", "layers", "blocks"):
                blocks = getattr(encoder, attr, None)
                if isinstance(blocks, nn.ModuleList) and len(blocks) > 0:
                    return blocks

    raise AttributeError(
        f"Could not locate transformer layer stack on {type(root).__name__}"
    )


def _get_cam_target_layer(detector: LoadedDetector) -> tuple[nn.Module, str]:
    """Return ``(target_module, layout)`` where layout is ``'cnn'`` or ``'vit_tokens'``."""
    kind = detector.spec.loader_kind
    model = detector.model
    if kind == "xade_effnet":
        return model.features[-1], "cnn"
    if kind in ("hf_softmax", "hf_sigmoid"):
        vit_root = getattr(model, "vit", None) or getattr(model, "vision_model", None) or model
        blocks = _resolve_transformer_layers(vit_root)
        return blocks[-2 if len(blocks) >= 2 else -1], "vit_tokens"
    if kind == "gend_clip":
        fe = getattr(model, "feature_extractor", model)
        vm = getattr(fe, "vision_model", fe)
        blocks = _resolve_transformer_layers(vm)
        return blocks[-2 if len(blocks) >= 2 else -1], "vit_tokens"
    raise ValueError(f"Unsupported loader_kind for sensitivity map: {kind!r}")


def _forward_fake_logit(detector: LoadedDetector, pil_crop: Image.Image) -> torch.Tensor:
    """Run a differentiable forward pass on one RGB crop and return scalar Fake logit."""
    kind = detector.spec.loader_kind
    if kind == "xade_effnet":
        x = detector.transform(pil_crop).unsqueeze(0).to(detector.device)
        x.requires_grad_(True)
        logits = detector.model(x)
        return logits[0, detector.fake_idx]
    if kind == "hf_sigmoid":
        inputs = detector.processor(images=[pil_crop], return_tensors="pt").to(detector.device)
        if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
            inputs["pixel_values"].requires_grad_(True)
        logits = detector.model(**inputs).logits
        return logits[0, 0]
    if kind == "hf_softmax":
        inputs = detector.processor(images=[pil_crop], return_tensors="pt").to(detector.device)
        if "pixel_values" in inputs and isinstance(inputs["pixel_values"], torch.Tensor):
            inputs["pixel_values"].requires_grad_(True)
        logits = detector.model(**inputs).logits
        return logits[0, detector.fake_idx]
    if kind == "gend_clip":
        x = detector.model.feature_extractor.preprocess(pil_crop).unsqueeze(0).to(detector.device)
        x.requires_grad_(True)
        logits = detector.model(x)
        return logits[0, detector.fake_idx]
    raise ValueError(f"Unsupported loader_kind={kind!r}")


def _normalize_clean_map(raw_map: np.ndarray, blur_ksize: int = 21, floor_pct: float = 25.0) -> np.ndarray:
    """Suppress low-level background noise and normalize smoothly onto ``[0, 1]``."""
    arr = np.maximum(np.asarray(raw_map, dtype=np.float32), 0.0)
    if arr.size == 0 or float(arr.max()) <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)

    floor = float(np.percentile(arr, floor_pct))
    cleaned = np.maximum(arr - floor, 0.0)
    k = max(3, int(blur_ksize) | 1)
    cleaned = cv2.GaussianBlur(cleaned, (k, k), sigmaX=k / 4.0)
    max_val = float(cleaned.max())
    if max_val > 1e-8:
        cleaned = cleaned / max_val
    return np.clip(cleaned, 0.0, 1.0).astype(np.float32)


def _activation_grad_to_cam(
    acts: torch.Tensor,
    grads: torch.Tensor,
    layout: str,
    target_size: tuple[int, int],
) -> np.ndarray:
    """Convert hooked activations & gradients into a ``[0, 1]`` facial sensitivity map."""
    if layout == "cnn":
        cam = torch.relu((acts[0] * torch.relu(grads[0])).sum(dim=0))
        blur_ksize = 15
    elif layout == "vit_tokens":
        token_grads = grads if grads.ndim == 2 else grads[0]
        patch_grads = token_grads[1:, :]
        n_patches = int(patch_grads.shape[0])
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches or side <= 0:
            raise ValueError(f"Expected square ViT patch grid, got n_patches={n_patches}")
        cam = patch_grads.norm(dim=-1).reshape(side, side)
        blur_ksize = 21
    else:
        raise ValueError(f"Unknown CAM layout={layout!r}")

    cam_np = cam.detach().cpu().numpy().astype(np.float32)
    out_h, out_w = int(target_size[0]), int(target_size[1])
    cam_resized = cv2.resize(cam_np, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return _normalize_clean_map(cam_resized, blur_ksize=blur_ksize, floor_pct=25.0)


def compute_gradcam_map(detector: LoadedDetector, crop_rgb: np.ndarray) -> np.ndarray:
    """Compute a normalized ``[0, 1]`` spatial sensitivity map highlighting suspicious face regions."""
    rgb = _to_contiguous_uint8_rgb(crop_rgb)
    pil_crop = Image.fromarray(rgb)
    target_layer, layout = _get_cam_target_layer(detector)

    captured: dict[str, torch.Tensor] = {}

    def _fwd_hook(_mod: nn.Module, _inp: tuple, out: Any) -> None:
        if isinstance(out, (tuple, list)):
            tensor_out = out[0]
        elif hasattr(out, "last_hidden_state"):
            tensor_out = out.last_hidden_state
        else:
            tensor_out = out
        if isinstance(tensor_out, torch.Tensor):
            tensor_out.retain_grad()
            captured["acts"] = tensor_out

    handle = target_layer.register_forward_hook(_fwd_hook)
    was_training = detector.model.training
    detector.model.eval()
    try:
        with torch.enable_grad():
            detector.model.zero_grad(set_to_none=True)
            target_logit = _forward_fake_logit(detector, pil_crop)
            target_logit.backward()

        acts = captured.get("acts")
        if acts is None or acts.grad is None:
            raise RuntimeError(f"Sensitivity map failed to capture gradients for {detector.spec.key}")
        return _activation_grad_to_cam(acts, acts.grad, layout=layout, target_size=rgb.shape[:2])
    finally:
        handle.remove()
        detector.model.zero_grad(set_to_none=True)
        if was_training:
            detector.model.train()


def overlay_heatmap(
    rgb_image: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.58,
    activation_floor: float = 0.22,
) -> np.ndarray:
    """Blend a ``[0, 1]`` heatmap transparently so low-activation skin stays clean and sharp."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
    if not (0.0 <= activation_floor < 1.0):
        raise ValueError(f"activation_floor must be in [0.0, 1.0), got {activation_floor}")

    rgb = _to_contiguous_uint8_rgb(rgb_image)
    h, w = rgb.shape[:2]
    cam = np.asarray(cam_map, dtype=np.float32)
    if cam.shape[:2] != (h, w):
        cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0.0, 1.0)

    strength = np.clip((cam - activation_floor) / (1.0 - activation_floor), 0.0, 1.0)
    mask = (alpha * (strength ** 0.85))[..., None]

    cam_u8 = np.clip(cam * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(cam_u8, cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - mask) * rgb.astype(np.float32) + mask * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def compute_ensemble_cam(
    router: DeepfakeDetectorRouter,
    crop_rgb: np.ndarray,
    model_keys: Sequence[str],
    alpha: float = 0.58,
    model_weights: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Compute suspicion-weighted ensemble sensitivity map, overlay RGB image, and per-model maps."""
    unique_keys = list(dict.fromkeys(model_keys))
    if not unique_keys:
        raise ValueError("model_keys must contain at least one model key")

    per_model: dict[str, np.ndarray] = {}
    for m_key in unique_keys:
        loaded = router.get_model(m_key)
        try:
            per_model[m_key] = compute_gradcam_map(loaded, crop_rgb)
        finally:
            if not router.keep_models_cached:
                router.unload_model(m_key)

    weights = [
        max(float(model_weights.get(m_key, 1.0)) if model_weights is not None else 1.0, 0.05)
        for m_key in unique_keys
    ]
    w_arr = np.asarray(weights, dtype=np.float32)
    w_arr = w_arr / float(w_arr.sum())

    stacked = np.stack([per_model[k] for k in unique_keys], axis=0)
    mean_cam = np.tensordot(w_arr, stacked, axes=(0, 0)).astype(np.float32)
    mean_cam = _normalize_clean_map(mean_cam, blur_ksize=11, floor_pct=15.0)
    return mean_cam, overlay_heatmap(crop_rgb, mean_cam, alpha=alpha), per_model


def assess_face_clarity(crop_rgb: np.ndarray) -> tuple[float, str]:
    """Measure crop Laplacian sharpness and map it to a human-readable quality tier."""
    sharp = compute_laplacian_sharpness(_to_contiguous_uint8_rgb(crop_rgb))
    if sharp >= 80.0:
        return round(sharp, 1), "High Clarity (Sharp Face)"
    if sharp >= 20.0:
        return round(sharp, 1), "Moderate Clarity (Compressed / Soft)"
    return round(sharp, 1), "Low Detail / Blurry Crop"


def compute_forensic_residual(crop_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute spatial high-pass texture/blending residual ``(norm_[0,1], rgb_visual)``."""
    rgb = _to_contiguous_uint8_rgb(crop_rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low = cv2.GaussianBlur(gray, (9, 9), sigmaX=2.0)
    hp = np.abs(gray - low)
    hp_smooth = cv2.GaussianBlur(hp, (5, 5), sigmaX=1.2)

    scale = float(np.percentile(hp_smooth, 99.0))
    if scale > 1e-6:
        norm = np.clip(hp_smooth / scale, 0.0, 1.0).astype(np.float32)
    else:
        norm = np.zeros_like(hp_smooth, dtype=np.float32)

    res_u8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(res_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    gray_rgb = np.repeat(gray[..., None], 3, axis=2)
    blended = 0.25 * gray_rgb + 0.75 * heat_rgb.astype(np.float32)
    return norm, np.clip(blended, 0, 255).astype(np.uint8)


def compute_zone_shares(cam_map: np.ndarray) -> dict[str, float]:
    """Partition sensitivity energy across anatomical face zones vs. outer border."""
    cam = np.maximum(np.asarray(cam_map, dtype=np.float32), 0.0)
    total = float(cam.sum())
    if cam.size == 0 or total <= 1e-8:
        return {z: 0.0 for z in ZONE_ORDER}

    h, w = cam.shape[:2]
    y1, y_eye, y_nose, y2 = int(round(0.14 * h)), int(round(0.44 * h)), int(round(0.64 * h)), int(round(0.88 * h))
    x1, x2 = int(round(0.14 * w)), int(round(0.86 * w))

    eyes = float(cam[y1:y_eye, x1:x2].sum())
    nose = float(cam[y_eye:y_nose, x1:x2].sum())
    mouth = float(cam[y_nose:y2, x1:x2].sum())
    core = eyes + nose + mouth
    outer = max(0.0, total - core)

    raw = {
        "Eyes & Forehead": eyes / total * 100.0,
        "Nose & Cheeks": nose / total * 100.0,
        "Mouth & Jawline": mouth / total * 100.0,
        "Outer Edge / Background": outer / total * 100.0,
    }
    return {k: round(raw[k], 1) for k in ZONE_ORDER}


def build_model_jury(target_face: FacePrediction, threshold: float) -> tuple[list[dict[str, Any]], str]:
    """Return per-model structured jury votes and a concise agreement label."""
    jury: list[dict[str, Any]] = []
    for key, score in target_face.model_scores.items():
        display = MODEL_SPECS[key].display_name if key in MODEL_SPECS else key
        vote = "Flagged Fake" if score >= threshold else "Rated Real"
        jury.append(
            {
                "model_key": key,
                "display_name": display,
                "p_fake": round(float(score), 4),
                "vote": vote,
            }
        )

    n_total = len(jury)
    n_flagged = sum(1 for row in jury if row["vote"] == "Flagged Fake")
    if n_total <= 1:
        label = "Single-Model Specialist"
    elif n_flagged == n_total:
        label = f"Unanimous Fake ({n_flagged}/{n_total} agree)"
    elif n_flagged == 0:
        label = f"Unanimous Real (0/{n_total} flagged)"
    else:
        label = f"Split Jury ({n_flagged}/{n_total} flagged)"
    return jury, label


def summarize_explanation(
    result: DetectionResult,
    target_face: FacePrediction,
    zone_shares: Mapping[str, float],
    clarity_score: float,
    clarity_label: str,
    model_jury: Sequence[Mapping[str, Any]],
    consensus_label: str,
    frame_index: int | None = None,
    timestamp_sec: float | None = None,
) -> tuple[str, str]:
    """Return ``(focus_status, plain_english_summary)`` with zero DSP jargon."""
    lines: list[str] = []
    p = float(target_face.p_fake)

    if target_face.verdict == "Fake":
        band = f"well above the Fake cutoff ({result.threshold:.3f})"
    elif target_face.verdict.startswith("Likely Fake"):
        band = f"just above cutoff ({result.threshold:.3f}) in the inspection zone - double-check visually"
    elif target_face.verdict.startswith("Likely Real"):
        band = f"just below cutoff ({result.threshold:.3f}) in the inspection zone - double-check visually"
    else:
        band = f"safely in the Real zone (below {result.t_safe_real:.3f})"
    lines.append(f"Verdict: {target_face.verdict} (Score {p:.1%}, {band}).")

    if len(model_jury) > 1:
        hi = max(model_jury, key=lambda r: float(r["p_fake"]))
        lo = min(model_jury, key=lambda r: float(r["p_fake"]))
        if consensus_label.startswith("Split Jury"):
            lines.append(
                f"Why it's split ({consensus_label}): {hi['display_name']} flagged Fake "
                f"({hi['p_fake']:.0%}), while {lo['display_name']} rated Real ({lo['p_fake']:.0%}). "
                "When detectors disagree like this, compression or small low-res crops can trigger false alarms."
            )
        else:
            lines.append(
                f"Detector agreement: {consensus_label} "
                f"(scores {lo['p_fake']:.0%}-{hi['p_fake']:.0%})."
            )

    inner_zones = [(k, float(zone_shares.get(k, 0.0))) for k in ZONE_ORDER[:-1]]
    top_inner, top_pct = max(inner_zones, key=lambda kv: kv[1])
    bg_pct = float(zone_shares.get("Outer Edge / Background", 0.0))
    if bg_pct > 42.0:
        focus_status = "Caution: Border / Background Drift"
        lines.append(
            f"Where it looked: {bg_pct:.0f}% of focus fell on the outer border/background "
            f"(only {top_pct:.0f}% on {top_inner}) — treat this heatmap with caution."
        )
    else:
        focus_status = f"Focused on Face ({100.0 - bg_pct:.0f}%)"
        lines.append(
            f"Where it looked: Mostly on the face ({100.0 - bg_pct:.0f}%), led by "
            f"{top_inner} ({top_pct:.0f}%)."
        )

    if clarity_score < 20.0:
        lines.append(
            f"Face clarity: {clarity_label} (sharpness {clarity_score:.1f}) — "
            "small or heavily compressed faces leave fewer reliable cues."
        )
    else:
        lines.append(f"Face clarity: {clarity_label} (sharpness {clarity_score:.1f}).")

    if frame_index is not None and result.frame_timeline:
        flagged_frames = sum(1 for row in result.frame_timeline if float(row["p_fake"]) >= result.threshold)
        t_str = f" at {timestamp_sec:.2f}s" if timestamp_sec is not None else ""
        lines.append(
            f"Video consistency: {flagged_frames}/{len(result.frame_timeline)} sampled frames looked suspicious, "
            f"peaking at frame #{frame_index}{t_str}."
        )

    return focus_status, "\n".join(lines)


def _verdict_rgb_color(verdict: str) -> tuple[int, int, int]:
    """Return high-contrast RGB color corresponding to the 4 verdict classes."""
    v = verdict.lower()
    if v.startswith("likely real"):
        return (102, 187, 106)
    if v.startswith("likely fake"):
        return (245, 124, 0)
    if "fake" in v:
        return (211, 47, 47)
    if "real" in v:
        return (46, 125, 50)
    return (120, 144, 156)


def annotate_faces(
    rgb_image: np.ndarray,
    face_predictions: Sequence[FacePrediction],
) -> np.ndarray:
    """Draw color-coded face bounding boxes & calibrated score badges onto an RGB image."""
    canvas = _to_contiguous_uint8_rgb(rgb_image).copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 240.0)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.45, min(0.85, min(h, w) / 720.0))

    for rank, fp in enumerate(face_predictions, start=1):
        x1, y1, x2, y2 = fp.bbox
        color_rgb = _verdict_rgb_color(fp.verdict)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color_rgb, thickness)

        short_tag = fp.verdict.replace(" (Inspection Requested)", " (?)")
        label = f"F{rank}: {short_tag} ({fp.p_fake:.3f})"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, max(1, thickness - 1))

        tx = max(0, min(x1, max(0, w - tw - 8)))
        if y1 >= th + baseline + 8:
            box_top = y1 - th - baseline - 8
            box_bot = y1
            text_y = y1 - baseline - 4
        else:
            box_top = y1
            box_bot = min(h, y1 + th + baseline + 8)
            text_y = box_bot - baseline - 4

        cv2.rectangle(canvas, (tx, box_top), (min(w, tx + tw + 8), box_bot), color_rgb, -1)
        cv2.putText(
            canvas,
            label,
            (tx + 4, text_y),
            font,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
    return canvas


def _load_rgb_image(image_input: str | Path | Image.Image | np.ndarray) -> np.ndarray:
    if isinstance(image_input, (str, Path)):
        bgr = cv2.imread(str(image_input), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to read image: {image_input}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if isinstance(image_input, Image.Image):
        return _to_contiguous_uint8_rgb(np.asarray(image_input.convert("RGB"), dtype=np.uint8))
    return _to_contiguous_uint8_rgb(image_input)


def _read_video_frame_rgb(video_path: str | Path, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_index))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            for idx in range(int(frame_index) + 1):
                ok, bgr = cap.read()
                if not ok:
                    break
                if idx == int(frame_index):
                    break
        if not ok or bgr is None:
            raise ValueError(f"Failed to read frame_index={frame_index} from {video_path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _crop_from_bbox(rgb_image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
    """Slice ``bbox`` cleanly from ``rgb_image`` and resize to ``(224, 224)``."""
    h, w = rgb_image.shape[:2]
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(w, int(x1)))
    y1 = max(0, min(h, int(y1)))
    x2 = max(0, min(w, int(x2)))
    y2 = max(0, min(h, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    raw_crop = rgb_image[y1:y2, x1:x2]
    if raw_crop.size == 0:
        return None
    return cv2.resize(raw_crop, (224, 224), interpolation=cv2.INTER_AREA)


def _select_cam_models(
    models: Sequence[str],
    target_fp: FacePrediction,
    threshold: float,
    top_k: int | None,
) -> tuple[str, ...]:
    unique = tuple(dict.fromkeys(models))
    if top_k is None or top_k >= len(unique) or top_k <= 0:
        return unique
    scores = target_fp.model_scores
    if target_fp.p_fake >= threshold:
        ranked = sorted(unique, key=lambda k: scores.get(k, 0.0), reverse=True)
    else:
        ranked = sorted(unique, key=lambda k: scores.get(k, 1.0))
    return tuple(ranked[:top_k])


def _build_face_explanation(
    router: DeepfakeDetectorRouter,
    annotated_rgb: np.ndarray,
    crop_rgb: np.ndarray,
    result: DetectionResult,
    target_fp: FacePrediction,
    alpha: float,
    frame_index: int | None = None,
    timestamp_sec: float | None = None,
    explain_top_k: int | None = None,
) -> FaceExplanation:
    cam_models = _select_cam_models(result.route.models, target_fp, result.threshold, explain_top_k)
    weights = target_fp.model_scores if target_fp.p_fake >= result.threshold else None
    cam_map, cam_overlay, per_model = compute_ensemble_cam(
        router,
        crop_rgb,
        cam_models,
        alpha=alpha,
        model_weights=weights,
    )
    res_map, res_rgb = compute_forensic_residual(crop_rgb)
    zones = compute_zone_shares(cam_map)
    clarity_score, clarity_label = assess_face_clarity(crop_rgb)
    model_jury, consensus_label = build_model_jury(target_fp, result.threshold)
    focus_status, summary = summarize_explanation(
        result=result,
        target_face=target_fp,
        zone_shares=zones,
        clarity_score=clarity_score,
        clarity_label=clarity_label,
        model_jury=model_jury,
        consensus_label=consensus_label,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )
    return FaceExplanation(
        annotated_rgb=annotated_rgb,
        crop_rgb=crop_rgb,
        cam_map=cam_map,
        cam_overlay_rgb=cam_overlay,
        residual_map=res_map,
        residual_rgb=res_rgb,
        per_model_cams=per_model,
        zone_shares=zones,
        model_jury=model_jury,
        clarity_score=clarity_score,
        clarity_label=clarity_label,
        consensus_label=consensus_label,
        focus_status=focus_status,
        summary=summary,
        target_face=target_fp,
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
    )


def explain_photo(
    router: DeepfakeDetectorRouter,
    image_input: str | Path | Image.Image | np.ndarray,
    result: DetectionResult,
    alpha: float = 0.58,
    target_face_index: int | None = None,
    explain_top_k: int | None = None,
) -> FaceExplanation | None:
    """Build bounding-box annotation, sensitivity overlay, model jury, and plain summary."""
    if not result.face_predictions:
        return None

    rgb_img = _load_rgb_image(image_input)
    annotated = annotate_faces(rgb_img, result.face_predictions)
    if target_face_index is not None:
        matches = [fp for fp in result.face_predictions if fp.face_index == target_face_index]
        target_fp = matches[0] if matches else max(result.face_predictions, key=lambda fp: fp.p_fake)
    else:
        target_fp = max(result.face_predictions, key=lambda fp: fp.p_fake)

    crop_rgb = _crop_from_bbox(rgb_img, target_fp.bbox)
    if crop_rgb is None:
        return None
    return _build_face_explanation(
        router=router,
        annotated_rgb=annotated,
        crop_rgb=crop_rgb,
        result=result,
        target_fp=target_fp,
        alpha=alpha,
        explain_top_k=explain_top_k,
    )


def _extract_video_gallery(
    video_path: str | Path,
    result: DetectionResult,
    max_gallery_frames: int = 6,
) -> list[dict[str, Any]]:
    """Capture annotated sampled-frame thumbnails & face crops for UI inspection."""
    timeline = result.frame_timeline
    if not timeline:
        return []

    n_pick = max(1, min(int(max_gallery_frames), len(timeline)))
    if len(timeline) <= n_pick:
        picked_indices = set(range(len(timeline)))
    else:
        picked_indices = {round(i * (len(timeline) - 1) / (n_pick - 1)) for i in range(n_pick)}
        peak_pos = max(range(len(timeline)), key=lambda i: float(timeline[i]["p_fake"]))
        picked_indices.add(peak_pos)
        if len(picked_indices) > n_pick:
            # Drop one non-peak interior slot so total stays bounded at max_gallery_frames
            for cand in sorted(picked_indices):
                if cand not in (0, len(timeline) - 1, peak_pos):
                    picked_indices.remove(cand)
                    break

    picked_rows = [timeline[i] for i in sorted(picked_indices)]
    wanted_frames = {int(row["frame_index"]): row for row in picked_rows}
    max_wanted = max(wanted_frames)

    frames_rgb: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    try:
        idx = 0
        while idx <= max_wanted:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            if idx in wanted_frames:
                frames_rgb[idx] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            idx += 1
    finally:
        cap.release()

    previews: list[dict[str, Any]] = []
    for row in picked_rows:
        f_idx = int(row["frame_index"])
        frame_rgb = frames_rgb.get(f_idx)
        if frame_rgb is None:
            continue
        f_preds = [fp for fp in result.face_predictions if fp.frame_index == f_idx]
        if not f_preds:
            continue
        top_fp = max(f_preds, key=lambda fp: fp.p_fake)
        annotated = annotate_faces(frame_rgb, f_preds)
        h, w = annotated.shape[:2]
        if w > 320:
            new_h = max(1, int(round(h * (320.0 / w))))
            annotated = cv2.resize(annotated, (320, new_h), interpolation=cv2.INTER_AREA)
        crop = _crop_from_bbox(frame_rgb, top_fp.bbox)
        p_fake_val = float(row["p_fake"])
        verdict_val = str(row.get("verdict") or classify_score(p_fake_val, result.route)[0])
        previews.append(
            {
                "frame_index": f_idx,
                "timestamp_sec": row.get("timestamp_sec"),
                "p_fake": p_fake_val,
                "verdict": verdict_val,
                "num_faces": int(row.get("num_faces", len(f_preds))),
                "annotated_rgb": annotated,
                "face_crop_rgb": crop,
            }
        )
    return previews


def explain_video(
    router: DeepfakeDetectorRouter,
    video_path: str | Path,
    result: DetectionResult,
    alpha: float = 0.58,
    explain_top_k: int | None = None,
    max_gallery_frames: int = 6,
) -> FaceExplanation | None:
    """Explain the highest-suspicion frame & face crop from a ``predict_video`` result."""
    if not result.frame_timeline or not result.face_predictions:
        return None

    peak_frame_row = max(result.frame_timeline, key=lambda row: float(row["p_fake"]))
    f_idx = int(peak_frame_row["frame_index"])
    t_sec = peak_frame_row.get("timestamp_sec")

    frame_rgb = _read_video_frame_rgb(video_path, f_idx)
    frame_face_preds = [fp for fp in result.face_predictions if fp.frame_index == f_idx]
    annotated = annotate_faces(frame_rgb, frame_face_preds)
    target_fp = max(frame_face_preds, key=lambda fp: fp.p_fake)

    crop_rgb = _crop_from_bbox(frame_rgb, target_fp.bbox)
    if crop_rgb is None:
        return None

    exp = _build_face_explanation(
        router=router,
        annotated_rgb=annotated,
        crop_rgb=crop_rgb,
        result=result,
        target_fp=target_fp,
        alpha=alpha,
        frame_index=f_idx,
        timestamp_sec=t_sec,
        explain_top_k=explain_top_k,
    )
    exp.sampled_frame_previews = _extract_video_gallery(
        video_path, result, max_gallery_frames=max_gallery_frames
    )
    return exp
