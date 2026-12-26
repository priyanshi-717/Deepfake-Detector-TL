# Deployment and Demo Guide

## 1. Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the MediaPipe BlazeFace weights (`~230 KB`) and the selected HuggingFace checkpoints (`~87 MB` for `community_vit`, `~354 MB` for `siglip_v1`) into the local cache.

## 2. Deploying to Streamlit Community Cloud

1. Push your branch to GitHub (keep datasets, `outputs/`, and local model checkpoints out of git).
2. Sign in at `https://share.streamlit.io` and select **Create app**.
3. Choose repository `manthansonarkar/Deepfake-Detector-TL`, branch `feature/25113081-Manthan-Rahul-Sonarkar`, and main file `app.py`.
4. Streamlit Cloud installs Python packages from `requirements.txt` and OS packages from `packages.txt` (`ffmpeg`, `libgl1`, `libglib2.0-0`).
5. Free Streamlit Community Cloud containers provide roughly `1 GB` of RAM. Use **Single Model** mode (`community_vit` at `~87 MB` weights) on Streamlit Cloud so memory stays below the limit.

## 3. Deploying to HuggingFace Spaces

1. Create a new Space on `https://huggingface.co/spaces` and select **Streamlit** as the SDK.
2. Push `app.py`, `src/`, `requirements.txt`, `packages.txt`, and `.streamlit/`.
3. In the Space's `README.md` header, set `sdk_version` to match `requirements.txt`:

```yaml
---
title: Deepfake Detector
sdk: streamlit
sdk_version: 1.50.0
app_file: app.py
---
```

4. HuggingFace free CPU Basic Spaces include `16 GB` of RAM, which comfortably runs **Compare Both (ViT + SigLIP2)** side by side. Switching to **Single Model** still helps if you want faster cold starts.

## 4. Two-Minute Demo Outline

1. **0:00 - 0:25:** Problem overview and pipeline flow (face detection, padded crop, ViT vs. SigLIP2 comparison, temporal aggregation).
2. **0:25 - 0:55:** Image Analyzer demo: load a real photo and a synthetic face, inspect the bounding box, padded crop, model scores, 2D FFT spectrum, and JSON export.
3. **0:55 - 1:35:** Video Analyzer demo: load a short clip, adjust frame sampling count, and review the frame-by-frame suspicion timeline, temporal consistency stats, and top suspicious frames.
4. **1:35 - 2:00:** Benchmark output (`scripts/evaluate_benchmark.py` confusion matrices and ROC curves) and false-positive failure modes such as heavy JPEG compression and smoothing filters.
