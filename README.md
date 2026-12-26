# Deepfake Detector (Image & Video Analyzer)

An image and video deepfake analysis tool built with OpenCV, MediaPipe, PyTorch, HuggingFace Transformers, and Streamlit. Given an image or short video clip, the pipeline locates faces, crops them with surrounding context padding, runs one or more pre-trained vision classifiers side by side, and reports per-face, per-frame, and aggregated verdicts alongside basic frequency-domain cues.

## Project Structure

```text
Deepfake-Detector-TL/
├── app.py                        # Streamlit web interface (Image, Video, Model Info tabs)
├── src/
│   ├── face_detector.py          # MediaPipe Tasks / legacy detector + OpenCV Haar fallback
│   ├── video_utils.py            # Evenly spaced video frame sampling and metadata extraction
│   ├── detector.py               # HuggingFace classifier registry, label normalization, ensembling
│   ├── forensics.py              # 2D FFT high-frequency ratio, Laplacian boundary ratio, noise residual
│   ├── pipeline.py               # Image & video orchestration + temporal score aggregation
│   └── reporting.py              # Accuracy, precision, recall, F1, ROC-AUC, confusion matrix plots
├── scripts/
│   ├── extract_faces.py          # CLI to extract padded face crops from an image or video
│   ├── analyze_media.py          # CLI inference with JSON export
│   └── evaluate_benchmark.py     # Benchmark runner for labeled real/ and fake/ datasets
├── docs/
│   ├── architecture.md           # Pipeline design and aggregation details
│   ├── evaluation_notes.md       # Benchmark results, crop margin study, and failure modes
│   └── deployment.md             # Local, Streamlit Cloud, HuggingFace Spaces, and demo notes
├── reports/                      # Saved benchmark JSON summaries and confusion matrix plots
└── tests/                        # Unit tests for detection, video sampling, pipeline, and metrics
```

## Setup

Python 3.10–3.12 is recommended (tested on Python 3.11.17).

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

In the sidebar, you can switch between dual-model comparison (`CommunityForensics ViT-Small` + `SigLIP2`) and single-model mode, pick the face detection backend (`auto`, `mediapipe`, or `haar`), tune crop padding (`0.35` default), adjust the classification threshold, and configure video frame sampling and temporal aggregation (`top_k_mean`, `mean`, or `max`).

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
  --json-out outputs/result.json
```

Evaluate models against any folder containing `real/` and `fake/` subdirectories:

```bash
python scripts/evaluate_benchmark.py path/to/dataset \
  --models community_vit siglip_v1 vit_dima806 \
  --output-dir reports/run1
```

## Supported Classifiers

| Key | HuggingFace Model | Backbone | Notes |
| --- | --- | --- | --- |
| `community_vit` | `buildborderless/CommunityForensics-DeepfakeDet-ViT` | ViT-Small (384px) | Sigmoid head trained across thousands of image generators |
| `siglip_v1` | `prithivMLmods/deepfake-detector-model-v1` | SigLIP2 (512px) | Softmax classifier for synthetic vs. real faces |
| `vit_v2` | `prithivMLmods/Deep-Fake-Detector-v2-Model` | ViT-Base (224px) | General realism vs. deepfake classifier |
| `vit_dima806` | `dima806/deepfake_vs_real_image_detection` | ViT-Base (224px) | Older ViT baseline for facial deepfake checks |

## Benchmark Summary & Limitations

Tested on a 40-image public subset (`TheKernel01/140k-Real-and-Fake-Faces` `test` split, 20 real / 20 StyleGAN), the 3-model ensemble reached `95.0%` accuracy (`0` false positives, `2` false negatives, `0.9474` F1), with `siglip_v1` alone at `92.5%` accuracy (`0.9750` ROC-AUC) and `community_vit` at `82.5%` accuracy (`0.9900` ROC-AUC, `0` false positives).

On a 20-clip low-resolution (`112x112`) compressed DFDC video subset (`dfb-data/deep-fake-detection-cropped`), image-trained models showed significant domain shift (`50%–55%` accuracy for `community_vit`/`siglip_v1` due to missed heavily compressed swaps; `45%` accuracy with `10/10` false positives for `vit_dima806`). Full numbers, confusion matrices, and crop-margin ablations are documented in [docs/evaluation_notes.md](docs/evaluation_notes.md).

## Running Tests

```bash
pytest -v
```

## Contributing

See [Contributing.md](Contributing.md) for branch and pull request guidelines. Do not commit API keys, model checkpoints, or datasets.
