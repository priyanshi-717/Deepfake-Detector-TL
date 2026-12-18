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
**Status:** ⬜ Planned

### Objectives
- Design and build the interactive **Streamlit** application (`app.py`) implementing the **Track-Routed Detection UI** for both **Photos** (`Classic GAN` / `Modern Gen-AI` / `Face-Swap Still` / `Auto All-4`) and **Short Videos** (`N_FRAMES=16, mean` fixed; `Face-Swap` / `Full AI-Generated` / `Lip-Sync & Reenactment` / `Auto Lean-3`) with calibrated per-track thresholds.
- Implement **visual explainability** features so predictions are transparent rather than black-box:
  - **Grad-CAM / Attention Heatmap overlay** highlighting facial regions driving the Real vs. Fake prediction.
  - **Frequency-domain (FFT) artifact view** on cropped faces.
  - **Frame-by-frame confidence timeline chart** and suspicious-frame preview for short videos.
  - Multi-face bounding boxes with per-face Real/Fake confidence scores.

### Deliverables
- [ ] Modular inference + explainability code (`src/detector.py`, `src/explainability.py`)
- [ ] Polished Streamlit UI (`app.py`) tested end-to-end on diverse photo and video inputs

### Notes / Findings
- *To be updated during UI development.*

---

## 📅 Week 4 — Public Deployment, Documentation & Submission
**Status:** ⬜ Planned

### Objectives
- Deploy the Streamlit application publicly on **HuggingFace Spaces** (`sdk: streamlit`, 16 GB RAM) and verify cold-start, weight downloading, and inference latency on 2-vCPU hosting.
- Finalize `README.md` with architecture diagram/pipeline, installation steps, Colab benchmark comparison results, live app link, and 2-minute demo video.
- Perform final repository hygiene check (no API keys, credentials, datasets, or large weights tracked) and submit the Pull Request from `feature/24117071-SAIVASHISTA` to `priyanshi-717:main`.

### Deliverables
- [ ] Live public Streamlit app URL
- [ ] Finalized `README.md` & `implementation.md`
- [ ] 2-minute demo video
- [ ] Pull Request submitted (not self-merged) + Fork URL & PR URL shared for evaluation
