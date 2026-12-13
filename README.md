# Deepfake Video & Image Detection Pipeline

A modular, locally runnable deepfake detection pipeline combining cascaded face detection, identity tracking, multi-backbone frame-level inference, and temporal aggregation.

## Methodology & Pipeline Architecture

1. **Media Ingestion & Guardrails (`src/pipeline/media.py`)**
   - Supports video (`.mp4`, `.avi`, `.mov`) and image inputs with upfront validation for corrupt streams, minimum resolution, and duration limits.
   - Uniformly samples frames across clips (`48` frames/clip) for predictable CPU/GPU runtime.

2. **Cascaded Face Detection & Identity Tracking (`src/pipeline/faces.py`, `src/pipeline/extract.py`, `src/pipeline/tracking.py`)**
   - **Primary Detector:** MediaPipe BlazeFace (`y_shift = 0.08`, `margin = 0.05`) for fast close/medium-range face localization.
   - **Fallback Detector:** OpenCV YuNet triggered only on `NO_FACE` clips via `extract_with_fallback`, with crop margins automatically scaled (`YUNET_BOX_RATIO = 0.90` in `margin_for`) to match BlazeFace's physical crop size.
   - **Tracking:** Links detections across sampled frames and selects the primary face track to prevent identity switching in multi-face clips.

3. **Frame-Level Inference (`src/models/`)**
   - **EfficientNet-B0 (`effnet_b0_ffpp`):** Fine-tuned on FaceForensics++ (C23), run with `normalize=False`. Verified empirical class-index inversion (`fake_idx=0` vs. documented `fake_idx=1`).
   - **ViT-B/16 (`vit_b16_dfd_v2`):** Cross-architecture baseline evaluated under the same extraction pipeline.

4. **Temporal Aggregation (`src/pipeline/aggregate.py`)**
   - Defaults to `median` (`DEFAULT_AGGREGATOR = "median"`) across scored frames for outlier resistance with zero tunable parameters, while retaining `top-k` and `smoothed top-k` as optional modes (currently untested on partially manipulated clips).

## Verified Progress (FF++ C23 Dev Subset, n = 48 clips)

- **Extraction Cascade:** `45/48` clips extracted via BlazeFace; remaining `3/48` distant outdoor `DeepFakeDetection` clips recovered by YuNet fallback (`48/48` usable).
- **Crop-Margin Sweep (`n = 45`):** `effnet_b0_ffpp` (`fake_idx=0`) peaks at `margin = 0.05` with **AUC = 0.91 (95% bootstrap CI: [0.81, 0.99])** (`P(fake|real) = 0.034`, `P(fake|fake) = 0.635`); `vit_b16_dfd_v2` remains near chance (`AUC = 0.38`, CI `[0.21, 0.55]`).
- **Aggregation Check:** All six tested aggregators perform within `0.90–0.92` AUC with overlapping CIs on whole-clip FF++ fakes; `median` selected as default.

## Roadmap

- [x] **Phase 1:** Media ingestion, BlazeFace + YuNet fallback cascade, multi-face identity tracking
- [x] **Phase 2:** EfficientNet-B0 & ViT-B/16 wrappers, label-mapping verification, crop-margin sweep, temporal aggregation comparison
- [ ] **Phase 3A:** Degradation stress tests (JPEG, Gaussian blur, low-light, H.264 / WhatsApp-style double compression)
- [ ] **Phase 3B:** ONNX export, INT8 quantization, latency & memory benchmarking
- [ ] **Phase 3C:** Zero-shot cross-dataset evaluation, calibration (ECE / reliability curves), and uncertainty banding on Celeb-DF (v2)
