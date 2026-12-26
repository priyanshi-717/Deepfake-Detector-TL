# Deployment and Demo Guide

## 1. Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the selected HuggingFace model weights (`~340 MB` per model) into the local HuggingFace cache.

## 2. Deploying to Streamlit Community Cloud

1. Push your branch or repository to GitHub (no model weights or private datasets should be committed).
2. Sign in at `https://share.streamlit.io` and select **Create app**.
3. Choose repository `manthansonarkar/Deepfake-Detector-TL`, branch `feature/25113081-Manthan-Rahul-Sonarkar`, and main file `app.py`.
4. Streamlit Cloud automatically installs Python packages from `requirements.txt` and OS packages from `packages.txt` (`ffmpeg`, `libgl1`, `libglib2.0-0`).

## 3. Deploying to HuggingFace Spaces

1. Create a new Space on `https://huggingface.co/spaces` and select **Streamlit** as the SDK.
2. Push the repository contents (`app.py`, `src/`, `requirements.txt`, `packages.txt`, `.streamlit/`).
3. In the Space's `README.md` header, include:

```yaml
---
title: Deepfake Detector
sdk: streamlit
sdk_version: 1.41.0
app_file: app.py
---
```

4. Keep the default single-model or lazy-loading mode enabled on free CPU Spaces to stay well within memory limits.

## 4. Two-Minute Demo Video Outline

1. **0:00–0:25:** Problem overview and pipeline architecture (face detection -> padded crop -> ViT vs. SigLIP2 comparison -> temporal aggregation).
2. **0:25–0:55:** Image Analyzer demo—upload a real photo and a synthetic/manipulated face, show bounding box, cropped face, model confidence scores, and FFT spectrum.
3. **0:55–1:35:** Video Analyzer demo—upload a short clip, adjust frame sampling count, inspect the per-frame fake-probability timeline and top suspicious frames.
4. **1:35–2:00:** Benchmark evaluation output (`scripts/evaluate_benchmark.py` confusion matrix) and honest discussion of false positives (heavy JPEG compression, beauty filters).
