# Deepfake Detector (Transfer Learning)

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`  
> **Status:** Weeks 1 & 2 Complete (`MediaPipeFaceExtractor` + Multi-Track Benchmarking & Track-Routed Lock) · Weeks 3–4 Upcoming

An explainable **Deepfake & Synthetic Media Detection** pipeline for **photos and short videos**, built with **OpenCV**, **MediaPipe**, **PyTorch / HuggingFace**, and **Streamlit**. The pipeline extracts cropped human faces via `MediaPipeFaceExtractor`, evaluates open pre-trained deepfake/Gen-AI specialists across 6 manipulation tracks, and routes user uploads to the optimal calibrated detector or ensemble for public deployment on **HuggingFace Spaces (16 GB RAM, 2 vCPU)**.

---

## 📁 Repository Structure

```text
Deepfake-Detector-TL/
├── src/
│   ├── __init__.py                              # Public package exports
│   ├── face_extractor.py                        # MediaPipe Tasks FaceDetector (photos & videos)
│   └── download_datasets.py                     # Reproducible CLI to download all 6 benchmark tracks
├── tests/
│   └── test_face_extractor.py                   # Automated pytest suite (14 functions, 21 cases)
├── notebooks/
│   ├── 01_face_extraction_mediapipe.ipynb       # Week 1 Colab notebook (setup, tests, demos)
│   └── 02_model_benchmarking_and_tuning.ipynb   # Week 2 multi-track benchmark & threshold tuning
├── outputs/
│   └── week2/                                   # Saved Week 2 benchmark PNG charts & heatmaps
├── samples_week1_chcek/                         # Sample test photos/videos
├── summary_doc_files/
│   ├── week1_codes_summary.docx                 # Detailed Week 1 walkthrough
│   ├── week2_codes_summary.docx                 # Detailed Week 2 code & benchmark walkthrough
│   └── week2_round1_benchmark.jpg               # Round 1 screening evidence plot
├── requirements.txt                             # Core pipeline dependencies
├── implementation.md                            # 4-week implementation plan & milestone log
├── findings.md                                  # Full empirical findings, tables & edge cases
├── Contributing.md                              # Contribution workflow & PR guidelines
└── README.md                                    # Project overview & replication guide
```

---

## 🚀 Replication Walkthrough (Step-by-Step)

### 1. Clone & Set Up Python Environment
```bash
git clone -b feature/24117071-SAIVASHISTA https://github.com/saivashista-23/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL

# Core Week 1 dependencies (MediaPipe face extraction & pytest suite)
pip install -r requirements.txt

# Additional packages for dataset replication & Week 2 notebook benchmarking
pip install kagglehub huggingface_hub pandas pyarrow requests torch torchvision timm transformers safetensors scikit-learn matplotlib
```

> **Kaggle Authentication Note:** Several benchmark tracks pull curated subsets from Kaggle via `kagglehub`. Before running the dataset downloader, authenticate once via `~/.kaggle/kaggle.json` or `python -c "import kagglehub; kagglehub.login()"`.

### 2. Verify Week 1 Face Extraction (`src/face_extractor.py`)
Run the automated regression suite (`14` test functions, `21` cases across geometry clamping, cache reuse, zero-face/corrupt handling, and end-to-end photo/video checks):
```bash
pytest -v tests/test_face_extractor.py
```

Or run the Week 1 Colab notebook directly:  
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saivashista-23/Deepfake-Detector-TL/blob/feature/24117071-SAIVASHISTA/notebooks/01_face_extraction_mediapipe.ipynb)

<details>
<summary>Quick Python API Example (<code>MediaPipeFaceExtractor</code>)</summary>

```python
from src.face_extractor import MediaPipeFaceExtractor

with MediaPipeFaceExtractor() as extractor:
    # Photo -> list[ExtractedFace]
    faces = extractor.extract_from_image("photo.jpg")

    # Video -> dict (with optional saving of sampled frames & face crops)
    result = extractor.extract_from_video(
        "clip.mp4",
        num_frames=16,
        max_faces_per_frame=3,
        save_frames_dir="outputs/frames",
        save_faces_dir="outputs/faces",
    )
```
</details>

### 3. Replicate All Benchmark Datasets (`1` Command)
`data/` is excluded from Git via `.gitignore`. Use [`src/download_datasets.py`](src/download_datasets.py) to deterministically download and `MediaPipe`-verify all **6 balanced benchmark tracks** (`seed=42`, zero clip/filename overlap across tracks):

```bash
# Download all 6 core Photo + Video benchmark tracks into data/
python -m src.download_datasets --tracks all

# Optional: include the wild mixed Kaggle dataset (data/photos/) used in Track 2b
python -m src.download_datasets --tracks all --include-wild

# Or fetch individual tracks (e.g., only Photo Track 1 & Video Track 2)
python -m src.download_datasets --tracks photo-t1 video-t2
```

| CLI Track Flag | Output Directory | Contents & Composition |
| :--- | :--- | :--- |
| `photo-t1` | `data/face_photos/` | **600 images** (`300` FFHQ real + `300` StyleGAN fake) from `xhlulu/140k-real-and-fake-faces` (`test` split) |
| `photo-t2` | `data/photo_tracks/track2_genai/` | **200 portraits** (`100` `valid/real` FFHQ + `100` `MediaPipe`-verified `GPT-4o`, `FLUX`, `DALL-E 3`, `Midjourney`, `Aurora`, `SD3` via Rapidata) + `manifest.csv` |
| `photo-t3` | `data/photo_tracks/track3_faceswap/` | **200 stills** (`100` real + `100` `Celeb-DF-v2` / `FF++ FaceSwap` / `Deepfakes`, disjoint from video tracks) + `manifest.csv` |
| `video-t1` | `data/videos/` | **300 videos** (`100` `celeb_real`, `100` `celeb_fake`, `100` non-overlapping `real_modern_pair`) from `reubensuju/celeb-df-v2` |
| `video-t2` | `data/videos/genai_fake/` | **100 videos** (`MediaPipe`-verified 2025 Gen-AI across `veo3`, `sora`, `veo2`, `wan2.1`, `hunyuan`, `ray2`, `alpha`, `pika2.2`, `pika`) + `genai_manifest.csv` |
| `video-t3` | `data/videos_track3/` | **200 videos** (`50` FakeAVCeleb real + `50` FF++ original + `50` Wav2Lip + `25` Face2Face + `25` NeuralTextures) + `track3_manifest.csv` |
| `wild-photos` *(opt.)* | `data/photos/` | **983 images** (`saurabhbagchi/deepfake-image-detection` — `521` contain `MediaPipe` faces; `462` non-face scenes skipped during Track 2b eval) |

### 4. Run the Benchmarking & Tuning Notebook
Open [`notebooks/02_model_benchmarking_and_tuning.ipynb`](notebooks/02_model_benchmarking_and_tuning.ipynb) in Jupyter or Colab and execute Sections 1–7:
- **Sections 1–2:** Environment check, `MediaPipeFaceExtractor` verification, and label-mapping sanity checks (`id2label` / sigmoid / PyTorch state dict).
- **Sections 3–4:** Clean `600`-photo StyleGAN benchmark + `400`-video (`Celeb-DF-v2` + `2025 Gen-AI`) `N_FRAMES` (`8/16/24/32`) & aggregation (`mean/top-k/p90/sharpness/majority`) sweep.
- **Sections 5A–5C:** Separate Photo/Video Youden ROC threshold calibration (`5`-fold CV) and simulated **`2-vCPU` CPU latency (`torch.set_num_threads(2)`)**.
- **Sections 6–7:** Track 3 lip-sync/reenactment benchmark (`GenD-CLIP-FF`) + **Unified Multi-Track Matrix** across **`1,521` Photos** and **`600` Videos (`N_FRAMES = 16, mean`)**.

---

## 🧭 System Pipeline & Week 2 Track-Routed Selection

```text
Photo / Short Video Upload
   │
   ▼  MediaPipeFaceExtractor (src/face_extractor.py)
   │  • BlazeFace Full-Range (conf ≥ 0.40, 25% bbox pad, 224×224 crops)
   │  • Fixed video sampling: N_FRAMES = 16, temporal aggregation = mean
   ▼
Track-Routed Detector Selection (calibrated Youden ROC thresholds)
   ├── Photo: Classic GAN (T1) ──────────► Top-3 (Hamz + CF + XADE)       [T = 0.5904 | 99.17% CV]
   ├── Photo: Modern Gen-AI (T2) ────────► Top-3 (Hamz + CF + XADE)       [T = 0.0824 | 81.00% CV]
   ├── Photo: Face-Swap Still (T3) ──────► Pair (Hamz + GenD-FF)          [T = 0.4140 | 91.00% CV]
   ├── Photo: Auto / Not Sure ───────────► Top-4 (All 4 Finalists)        [T = 0.3355 | 82.97% CV]
   │
   ├── Video: Suspect Face-Swap (T1) ────► Pair (Hamz + GenD-FF)          [T = 0.4318 | 89.00% CV]
   ├── Video: Suspect Full Gen-AI (T2) ──► CommunityForensics             [T = 0.0480 | 84.00% CV]
   ├── Video: Suspect Lip-Sync (T3) ─────► GenD-CLIP-FF                   [T = 0.4508 | 92.00% CV]
   └── Video: Auto / Not Sure ───────────► Lean-3 (Hamz + CF + GenD-FF)   [T = 0.2602 | 86.33% CV]
```

After dropping weak Round 1 candidates (`48.3%–64.5%` photo Acc) and `DeiT-Fake-v2` (`0.6343` photo / `0.3678` video AUC), benchmarking across all tracks proved that **no single 3-model ensemble wins every manipulation type**:

1. **`hamzenium/ViT-Deepfake-Classifier`** (`ViT-Base`, `85.8M`, OpenForensics) — Versatile partner boosting face-swaps (`0.9941` Photo T1 AUC, `0.8861` Video T1 AUC).
2. **`buildborderless/CommunityForensics-DeepfakeDet-ViT`** (`ViT-Small 384`, `21.8M`, CVPR 2025) — Classic GAN & 2025 Gen-AI specialist (`0.9997` Photo T1 AUC, **`0.9285` Video T2 Gen-AI AUC**, `0.7882` Wild Photos AUC).
3. **`viktorahnstrom/xade-deepfake-detector`** (`EfficientNet-B4`, `18.5M`, StyleGAN/FF++/Celeb-DF CNN) — Clean modern portrait specialist (`0.9965` Photo T1 AUC, **`0.8059` Photo T2 AUC**; raises `Top-3` **`GPT-4o` recall to `92.0%`** vs. `48.0%` without it), excluded from Video & Wild routes where it degrades (`0.4859–0.5745` AUC).
4. **`Ant-One/GenD_CLIP_L_14_FF`** (`CLIP ViT-L/14`, `304.0M`, FaceForensics++) — Face-Swap & Lip-Sync specialist (**`0.9612` Photo T3 AUC**, **`0.9849` Video T3 Lip-Sync AUC**, `0.9226` Video T1 AUC).

### Locked Week 3 UI Routing Table (`N_FRAMES = 16`, `mean` fixed)

| Upload | User Selection | Routed Model(s) | Calibrated `T` | `ROC_AUC` | `5-Fold CV Acc` | Notes / `2-vCPU` Speed |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Photo** | **Classic AI / GAN** *(Track 1)* | `Top-3 (Hamz+CF+XADE)` | `0.5904` | `0.9997` | **`99.17%`** | `99.50%` Youden Acc · **`4.41s`** CPU |
| **Photo** | **Modern Gen-AI Portrait** *(Track 2)* | `Top-3 (Hamz+CF+XADE)` | `0.0824` | `0.8571` | **`81.00%`** | `92%` GPT-4o recall · **`4.41s`** CPU |
| **Photo** | **Face-Swap Still** *(Track 3)* | `Pair (Hamz+GenD-FF)` | `0.4140` | `0.9492` | **`91.00%`** | Catches FF++ FaceSwap/Deepfakes |
| **Photo** | **Auto / Not Sure** *(Fallback)* | `Top-4 (All 4 Models)` | `0.3355` | `0.9021` | **`82.97%`** | `83.37%` Youden across `1,521` imgs |
| **Video** | **Suspect Face-Swap** *(Track 1)* | `Pair (Hamz+GenD-FF)` | `0.4318` | `0.9438` | **`89.00%`** | Celeb-DF-v2 face-swaps |
| **Video** | **Suspect Full AI-Generated** *(Track 2)* | `CommunityForensics` | `0.0480` | `0.9285` | **`84.00%`** | Veo3/Veo2/Sora/Wan2.1 · **`22.60s`** CPU |
| **Video** | **Suspect Lip-Sync** *(Track 3)* | `GenD-CLIP-FF` | `0.4508` | **`0.9849`** | **`92.00%`** | Wav2Lip/F2F/NT · **`31.77s`** CPU |
| **Video** | **Auto / Not Sure** *(Fallback)* | `Lean-3 (Hamz+CF+GenD-FF)` | `0.2602` | `0.9158` | **`86.33%`** | `86.50%` Youden across `600` vids |

---

## 📅 4-Week Roadmap

- [x] **Week 1 — Colab Setup & MediaPipe Face Extraction:** Built [`src/face_extractor.py`](src/face_extractor.py), [`tests/test_face_extractor.py`](tests/test_face_extractor.py), and [`notebooks/01_face_extraction_mediapipe.ipynb`](notebooks/01_face_extraction_mediapipe.ipynb).
- [x] **Week 2 — Multi-Track Benchmarking, Dataset CLI & Track-Routed Lock:** Added [`src/download_datasets.py`](src/download_datasets.py), evaluated `4` shortlisted models + `4` ensembles across **`1,521` Photos + `600` Videos (`6` tracks)**, locked fixed `N_FRAMES = 16` (`mean`), and documented calibrated Track-Routed thresholds in [`findings.md`](findings.md).
- [ ] **Week 3 — Explainable Streamlit Web App:** Build `src/detector.py`, `src/explainability.py`, and `app.py` with the Track-Routed UI, Grad-CAM/attention overlays, FFT frequency view, and video frame-by-frame timeline.
- [ ] **Week 4 — HuggingFace Spaces Deployment & Submission:** Deploy publicly on **HuggingFace Spaces** (16 GB RAM), record 2-minute demo video, and submit PR to `priyanshi-717:main`.
