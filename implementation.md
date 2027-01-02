# Weekly Implementation Plan & Progress Log

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`  
> **Target Deadline:** January 10, 2027  
> **Stack:** Python · OpenCV · MediaPipe · PyTorch / HuggingFace · Google Colab · Streamlit

This document tracks the 4-week implementation plan, technical decisions, experiment notes, and milestones so the final submission and documentation remain clear and reproducible.

---

## 📅 Week 1 — Environment Setup & MediaPipe Face Extraction
**Status:** ✅ Completed

### Objectives
- Set up the Google Colab environment (GPU runtime, dependencies: `opencv-python`, `mediapipe`, `torch`, `transformers`, `timm`, etc.) and define `requirements.txt`.
- Understand and implement face detection & cropping from **both photos and videos** using **OpenCV** and **MediaPipe**.
- Handle real-world edge cases cleanly:
  - Multiple faces in a single image or video frame.
  - Frames/images with zero faces detected.
  - Configurable video frame sampling (uniform / blur-filtered frame extraction) and bounding-box margin/padding.

### Deliverables
- [x] Reproducible Colab setup notebook (`notebooks/01_face_extraction_mediapipe.ipynb`)
- [x] Modular face-extraction utility (`src/face_extractor.py`) + unit tests (`tests/test_face_extractor.py`)
- [x] Initial `requirements.txt`, `findings.md`, and `summary_doc_files/week1_codes_summary.docx`

### Notes / Findings
- Switched to MediaPipe Tasks `FaceDetector` using **`blaze_face_full_range.tflite`** (from HuggingFace `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range`, cached outside Git in `~/.cache/deepfake_detector/`) after MediaPipe's GCS `full_range_sparse` URL returned 404.
- Tuned `min_detection_confidence=0.4` and `min_face_size=20` based on real-world testing (`IMG-20250106-WA0010.jpg`, FaceForensics++ `001.mp4`, and 60fps `.mkv`); added `save_frames_dir` / `save_faces_dir` to save extracted frames and cropped faces separately, plus an Image → PyTorch Tensor check in Colab. See `findings.md` for full details and Week 3 video speed optimization plan.

---

## 📅 Week 2 — Image Model Benchmarking, Parameter Tuning (`N_FRAMES`) & Final Selection
**Status:** ✅ Complete

### Objectives
- **Research & Select Pre-Trained Deepfake Detectors:** Identify top open, non-gated HuggingFace **image-based** models combining OpenForensics face specialists, CVPR 2025 cross-generator forensics, EfficientNet-B4 CNN, and FaceForensics++ CLIP specialists (`hamzenium/ViT-Deepfake-Classifier`, `buildborderless/CommunityForensics-DeepfakeDet-ViT`, `viktorahnstrom/xade-deepfake-detector`, `Ant-One/GenD_CLIP_L_14_FF`; plus `sakshamkr1/deitfake-v2` evaluated and excluded).
- **Multi-Track Off-the-Shelf Benchmarking & Ensemble Check:** Evaluate candidate models and ensembles across **all 6 Photo & Video Tracks (`1,521` MediaPipe-verified Photos + `600` Videos)** covering Classic GANs, Modern Gen-AI (`GPT-4o`, `FLUX`, `DALL-E 3`, `Midjourney`, `Veo3`, `Veo2`, `Sora`, `Wan2.1`), Wild `data/photos/`, Face-Swaps (`Celeb-DF-v2`, `FF++`), and Lip-Sync / Reenactment (`FakeAVCeleb Wav2Lip`, `FF++ Face2Face/NeuralTextures`). *(Blind fine-tuning on local data is avoided to prevent single-dataset overfitting.)*
- **Tune Video Inference Parameters (`N_FRAMES` & Aggregation):** Sweep `N_FRAMES` (`8`, `16`, `24`, `32`), score aggregation strategies (`mean`, `top-k mean`, `90th percentile`, `sharpness-weighted mean`, `majority vote`), and per-track Youden ROC thresholds to balance accuracy and `2-vCPU` latency on **HuggingFace Spaces (16 GB RAM)**.
- **Finalize Track-Routed UI Architecture:** Compare individual specialists vs. ensembles (`Top-3`, `Lean-3`, `Pair`, `Top-4`) across all tracks and lock per-track + `"Auto / Not Sure"` routing for Week 3.

### Deliverables
- [x] Benchmarking & parameter-tuning notebook (`notebooks/02_model_benchmarking_and_tuning.ipynb`) — Sections 1–7 executed cleanly (`1,521` Photos + `600` Videos across all 6 tracks + wild `data/photos/`, plus simulated `2-vCPU` latency)
- [x] Saved comparison metrics tables, ROC curves, confusion matrices, and 6-track heatmaps (in `notebooks/02_model_benchmarking_and_tuning.ipynb`, `findings.md`, and `README.md`)
- [x] Finalized **Track-Routed** Week 2 UI config (`N_FRAMES = 16`, `Agg = 'mean'` fixed; Photo router: `GAN / Gen-AI → Top-3`, `Face-Swap → Pair`, `Auto → Top-4`; Video router: `Face-Swap → Pair`, `AI-Gen → CommunityForensics`, `Lip-Sync → GenD-CLIP-FF`, `Auto → Lean-3`) documented for Week 3

### Notes / Findings
- Updated Week 2 plan: shifted from blind fine-tuning to off-the-shelf benchmarking across all deepfake domains plus `N_FRAMES`, aggregation, ensemble, and per-track threshold calibration (see `findings.md`).
- Audited `saurabhbagchi/deepfake-image-detection` (`data/photos/`, `983` files): `MediaPipe` filtering verified `521` face images (mixed Gen-AI/wild photography, skipping `462` non-face animals/landscapes), so we added clean `data/face_photos/` (`600` GAN/FFHQ), `data/photo_tracks/track2_genai/` (`200` modern Gen-AI vs `FFHQ valid`), and `data/photo_tracks/track3_faceswap/` (`200` unused `Celeb-DF`/`FF++` stills), alongside `400` Track 1/2 videos (`data/videos/`) and `200` Track 3 lip-sync/reenactment videos (`data/videos_track3/`).
- Locked public deployment on **HuggingFace Spaces** (16 GB RAM, `sdk: streamlit`). Initial Round 1 screening (`48.3%–64.5%` on photos) triggered a pivot to `ViT-Hamzenium`, `CommunityForensics`, `XADE-EffNetB4`, `DeiT-Fake-v2` (dropped: `0.6343` photo / `0.3678` video AUC), and later **`Ant-One/GenD_CLIP_L_14_FF`** after Track 3 exposed a lip-sync/FaceSwap gap (`0.6090` Top-3 AUC → **`0.9849` GenD-CLIP-FF AUC**, `31.77s` on 2-vCPU, `1785.8 MB` RSS).
- **Section 7 Multi-Track Lock (`N_FRAMES = 16, mean` fixed):** Track-based routing beats any fixed 3-model ensemble on both accuracy and CPU latency: **Photos** (`Auto Top-4` `0.9021` AUC / `82.97%` CV; `GAN/Gen-AI Top-3` `0.9997` / `0.8571` AUC in `4.41s`; `Face-Swap Pair` `0.9492` AUC / `91.00%` CV) and **Videos** (`Face-Swap Pair` `0.9438` AUC / `89.00%` CV; `AI-Gen CommunityForensics` `0.9285` AUC / `84.00%` CV in `22.60s`; `Lip-Sync GenD-CLIP-FF` `0.9849` AUC / `92.00%` CV in `31.77s`; `Auto Lean-3` `0.9158` AUC / `86.33%` CV). See `findings.md` for full matrices & thresholds.

---

## 📅 Week 3 — Explainable Streamlit Web Application
**Status:** ✅ Completed

### Objectives
- Design and build the interactive **Streamlit** application (`apps/app.py` + `src/ui_shared.py`) implementing the **Track-Routed Detection UI** for both **Photos** (`Classic AI / GAN Faces` / `Modern Gen-AI Portrait` / `Face-Swap Still` / `Auto / Not Sure`) and **Short Videos** (`N_FRAMES=16, mean` fixed; `Suspect Face-Swap` / `Suspect Full AI-Generated` / `Suspect Lip-Sync` / `Auto / Not Sure`) with empirical 4-class safety bands.
- Implement **human-intuitive visual explainability** (`src/explainability.py`) instead of opaque FFT plots:
  - Color-coded **multi-face bounding boxes** with calibrated 4-class verdicts (`Real`, `Likely Real`, `Likely Fake`, `Fake`).
  - Top-`k` ensemble **Grad-CAM / ViT sensitivity overlays** (`cam_overlay_rgb`) + **Spatial High-Pass Forensic Residual** (`residual_rgb`) highlighting smooth AI skin, compression blocks, and blending seams.
  - **Anatomical Zone Focus breakdown** (with border-drift caution flags), **Face Clarity** sharpness score, **AI Jury Vote** bar chart, **16-frame Video Suspicion Timeline**, and plain-English verdict bullets.

### Deliverables
- [x] Core Track-Routed inference engine (`src/detector.py`, exported via `src/__init__.py`) + unit/live tests (`tests/test_detector.py`)
- [x] Visual & plain-English explainability pipeline (`src/explainability.py`) + unit/live tests (`tests/test_explainability.py`)
- [x] Empirical 8-route Option B safety-band calibration & explainability demo (`notebooks/03_week3_calibration_and_e2e.ipynb`)
- [x] 5-screen guided Streamlit UI (`apps/app.py`, `src/ui_shared.py`, `apps/assets/`) + headless E2E tests (`tests/test_app.py`)
- [x] Public Streamlit deployment on ModelScope Studios ([`https://modelscope.ai/studios/saivashista/ai-deepfake-detector`](https://modelscope.ai/studios/saivashista/ai-deepfake-detector)) + OpenCV YuNet `libEGL.so.1` fallback, `transformers` 4.x/5.x Grad-CAM support, clean workspace layout (`apps/`, `deploy/`), and 54-test verification
- [x] Week 3 code walkthrough document (`summary_doc_files/week3_codes_summary.docx`)

### Notes / Findings
- **4-Class Option B Safety Bands:** Calibrated `T_safe_real` (`<= 5%` FNR) and `T_safe_fake` (`<= 5%` FPR) around each route's Youden `T_mid` across `1,521` photos and `600` videos (`9,176` crops), routing borderline scores to an explicit inspection band.
- **High-Pass Residual over 2D FFT:** Dropped raw 2D FFT plots in favor of a spatial high-pass residual map directly aligned with facial geometry, paired with plain-English "How to read this" guides in Screen 5 tabs.
- **Cloud Compatibility & Repo Polish:** Added OpenCV YuNet fallback (`src/face_extractor.py`), cross-version ViT layer resolution (`src/explainability.py`), uncropped Screen 1 portrait cards (`apps/assets/`), `active_scan_id` / Scan-step warmup button guards (`apps/app.py`), and organized files into `apps/` & `deploy/`.

---

## 📅 Week 4 — UI Upgrade, Final Evaluation Demo Video & PR Submission
**Status:** ⬜ Planned

### Objectives
- Upgrade and refine the Streamlit web UI (`apps/app.py`, `src/ui_shared.py`) for cleaner visual polish, responsiveness, and evaluator usability, and sync updates to the live ModelScope Studio.
- Finalize evaluation documentation (`README.md`, `findings.md`, `implementation.md`) with updated UI screenshots and live links.
- Perform a final repository hygiene check (no API keys, credentials, datasets, or large weights tracked), record the 2-minute evaluation demo video, and submit the Pull Request from `feature/24117071-SAIVASHISTA` to `priyanshi-717:main`.

### Deliverables
- [ ] Upgraded & polished Streamlit UI synced to the live public Studio URL
- [ ] Finalized evaluation `README.md`, `findings.md` & `implementation.md`
- [ ] 2-minute final evaluation demo video
- [ ] Pull Request submitted (not self-merged) + Fork URL & PR URL shared for evaluation
