# Deepfake Detector (Image & Video Analyzer)

An image and video deepfake analysis tool built with OpenCV, MediaPipe, PyTorch, HuggingFace Transformers, and Streamlit. Given an image or short video clip, the pipeline locates faces, crops them with context padding, runs one or more pre-trained vision classifiers side by side, and reports per-face, per-frame, and aggregated verdicts alongside frequency-domain cues.

## Project Structure

```text
Deepfake-Detector-TL/
├── .github/workflows/ci.yml      # Runs pytest on pushes and pull requests
├── app.py                        # Streamlit web app (Image, Video, Models tabs)
├── samples/                      # Lightweight sample images and H.264 clip for quick demoing
├── src/
│   ├── face_detector.py          # EXIF-aware loader, MediaPipe / Haar face detector
│   ├── video_utils.py            # Single-capture uniform video frame sampling
│   ├── detector.py               # HuggingFace classifier registry, tokenization, weighted ensembling
│   ├── forensics.py              # 2D FFT high-frequency ratio, Laplacian boundary ratio, noise residual
│   ├── pipeline.py               # Image & video orchestration, temporal consistency stats
│   └── reporting.py              # Binary metrics, threshold sweep, confusion matrix & ROC plots
├── scripts/
│   ├── extract_faces.py          # CLI to extract padded face crops from an image or video
│   ├── analyze_media.py          # CLI inference with optional forensics and JSON export
│   └── evaluate_benchmark.py     # Benchmark runner for labeled real/ and fake/ datasets
├── docs/
│   ├── assets/                   # UI screenshots
│   ├── architecture.md           # Pipeline design, aggregation formula, and temporal stats
│   ├── evaluation_notes.md       # Benchmark results, crop margin study, and failure modes
│   └── deployment.md             # Local, Streamlit Cloud, HuggingFace Spaces, and demo notes
├── reports/                      # Saved benchmark JSON summaries, confusion matrices, and ROC plots
└── tests/                        # Unit, CLI, and Streamlit AppTest suite
```

## Setup

Python 3.10 to 3.12 is recommended (tested on Python 3.11.17).

```bash
git clone https://github.com/manthansonarkar/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On the first run, the pipeline downloads the MediaPipe BlazeFace short-range model (`~230 KB`) to `~/.cache/deepfake_detector/` and caches the selected HuggingFace weights (`~87 MB` for `community_vit`, `~354 MB` for `siglip_v1`).

## Running the Web App

```bash
streamlit run app.py
```

In the sidebar, you can switch between dual-model comparison (`CommunityForensics ViT-Small` + `SigLIP2`) and single-model mode, pick the face detection backend (`auto`, `mediapipe`, or `haar`), tune crop padding (`0.35` default), adjust the classification threshold, and configure video frame sampling and temporal aggregation (`top_k_mean`, `mean`, or `max`). Bundled clips and portraits are available under the **Sample Media** selector in both analyzer tabs.

### Web UI Previews

| Image Analyzer | Video Analyzer |
| --- | --- |
| ![Image Analyzer UI](docs/assets/image_analyzer.png) | ![Video Analyzer UI](docs/assets/video_analyzer.png) |

## CLI Usage

Extract padded face crops from an image or video:

```bash
python scripts/extract_faces.py path/to/sample.mp4 --output-dir outputs/faces --num-frames 12
```

Run image or video classification and export JSON:

```bash
python scripts/analyze_media.py path/to/sample.mp4 \
  --models community_vit siglip_v1 \
  --num-frames 16 \
  --aggregation top_k_mean \
  --backend auto \
  --margin 0.35 \
  --include-forensics \
  --json-out outputs/result.json
```

Evaluate models against any folder containing `real/` and `fake/` subdirectories:

```bash
python scripts/evaluate_benchmark.py path/to/dataset \
  --models community_vit siglip_v1 \
  --margin 0.35 \
  --backend auto \
  --aggregation top_k_mean \
  --output-dir reports/run1
```

## Supported Classifiers

| Key | HuggingFace Model | Backbone | Notes |
| --- | --- | --- | --- |
| `community_vit` | `buildborderless/CommunityForensics-DeepfakeDet-ViT` | ViT-Small (384px) | Sigmoid head trained across 4,803 generators |
| `siglip_v1` | `prithivMLmods/deepfake-detector-model-v1` | SigLIP2 (512px) | Softmax classifier for synthetic vs. real faces |
| `vit_v2` | `prithivMLmods/Deep-Fake-Detector-v2-Model` | ViT-Base (224px) | General realism vs. deepfake classifier |
| `vit_dima806` | `dima806/deepfake_vs_real_image_detection` | ViT-Base (224px) | Older ViT baseline for facial deepfake checks |

## Benchmark Summary & Limitations

Tested on a 100-image public subset (`TheKernel01/140k-Real-and-Fake-Faces` `test` split, 50 real / 50 StyleGAN), the default two-model pair (`community_vit + siglip_v1`) reached `88.0%` accuracy (`0` false positives, `0.8636` F1, `0.9896` ROC-AUC) at `threshold = 0.50`, improving to `94.0%` accuracy (`0.9362` F1, `0` false positives) at a calibrated `threshold = 0.40`. Individually at `0.50`, `community_vit` scored `84.0%` (`0.9904` ROC-AUC, `0` false positives) and `siglip_v1` scored `83.0%` (`0.9492` ROC-AUC), while `vit_v2` (`50.0%`) and `vit_dima806` (`54.0%`) lagged behind.

On a 40-clip low-resolution (`112x112`) compressed DFDC video subset (`dfb-data/deep-fake-detection-cropped`), image-trained models showed strong domain shift (`50.0%` to `52.5%` accuracy for `community_vit` and `siglip_v1`, `37.5%` for `vit_v2`, and `47.5%` with `19/20` false positives for `vit_dima806`). Full numbers, threshold sweeps, crop-margin ablations (`0.20` vs `0.35`), confusion matrices, and ROC curves are documented in [docs/evaluation_notes.md](docs/evaluation_notes.md).

## Running Tests

```bash
pytest -v
```

## Contributing

See [Contributing.md](Contributing.md) for branch and pull request guidelines. Do not commit API keys, model checkpoints, or datasets.
