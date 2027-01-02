# 🛡️ Deepfake Detector (Transfer Learning)

> **Live Demo (ModelScope Studios):** [**Launch AI Media Authenticity Detector**](https://modelscope.ai/studios/saivashista/ai-deepfake-detector) · **Contributor:** `saivashista-23` (`24117071` — Sai Vashista) · **Branch:** `feature/24117071-SAIVASHISTA`  
> **Status:** Weeks 1–3 Complete (Core Engine, Calibration, Streamlit Studio & Cloud Deployment) · Week 4 Upcoming (UI Upgrade, Demo Video & Final PR)

An explainable **Deepfake & Synthetic Media Detection** system for **photos and short `.mp4` videos**. Instead of giving an uncalibrated black-box percentage, it routes each upload to the strongest calibrated specialist ensemble for that manipulation domain, scores borderline cases into a human-inspection zone, and explains *why* in plain English alongside visual forensic overlays.

---

## ⚡ Quick Start

### Option A — Try the Live Web App (No Setup)
Open the public **ModelScope Studio** (`Free 2 vCPU / 16 GB RAM`):  
👉 **[https://modelscope.ai/studios/saivashista/ai-deepfake-detector](https://modelscope.ai/studios/saivashista/ai-deepfake-detector)**

> **Note:** On initial page load, wait **3–4 seconds** while the Streamlit UI and Screen 1 preview video finish loading.

### Option B — Run Locally or via Docker
```bash
# 1. Clone the repository & branch
git clone -b feature/24117071-SAIVASHISTA https://github.com/saivashista-23/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL

# 2. Install all core & Streamlit UI dependencies
pip install -r requirements.txt

# 3. Launch the 5-screen guided Streamlit app
streamlit run apps/app.py
```

<details>
<summary>Run with Docker (uses <code>deploy/Dockerfile</code> &amp; <code>deploy/packages.txt</code>)</summary>

```bash
docker build -f deploy/Dockerfile . -t ai-deepfake-detector
docker run -p 8501:8501 ai-deepfake-detector
```
</details>

---

## 🧭 How the System Works

### End-to-End Pipeline
```text
Photo / Short .mp4 Upload (EXIF auto-corrected; video <= 16 frames, mean pooled)
   │
   ▼  MediaPipeFaceExtractor (src/face_extractor.py)
   │  • BlazeFace Full-Range (conf >= 0.40, 25% padding, 224×224 crops)
   │  • Automatic OpenCV YuNet fallback on headless Linux containers without libEGL.so.1
   ▼
Track-Routed Specialist Ensemble (src/detector.py)
   ├── Photo: Classic AI / GAN (T1) ────────► Top-3 (Hamz + CF + XADE)     [T = 0.5904 | 99.17% CV]
   ├── Photo: Modern Gen-AI Portrait (T2) ──► Top-3 (Hamz + CF + XADE)     [T = 0.0824 | 81.00% CV]
   ├── Photo: Face-Swap Still (T3) ─────────► Pair (Hamz + GenD-FF)        [T = 0.4140 | 91.00% CV]
   ├── Photo: Auto / Not Sure ──────────────► Top-4 (All 4 Models)         [T = 0.3355 | 82.97% CV]
   │
   ├── Video: Suspect Face-Swap (T1) ───────► Pair (Hamz + GenD-FF)        [T = 0.4318 | 89.00% CV]
   ├── Video: Suspect Full AI-Gen (T2) ─────► CommunityForensics           [T = 0.0480 | 84.00% CV]
   ├── Video: Suspect Lip-Sync (T3) ────────► GenD-CLIP-FF                 [T = 0.4508 | 92.00% CV]
   └── Video: Auto / Not Sure ──────────────► Lean-3 (Hamz + CF + GenD-FF) [T = 0.2602 | 86.33% CV]
   ▼
Explainability & 5-Screen Wizard UI (src/explainability.py + apps/app.py)
   └── 4-Class Safety-Band Verdict + Grad-CAM Overlay + High-Pass Residual + AI Jury + Plain Summary
```

### The 4 Specialist Detectors
Benchmarking proved that **no single model or fixed 3-model ensemble wins every manipulation type**, so routes combine 4 non-gated HuggingFace specialists:

| Model Key | HuggingFace Model | Backbone (`Params`) | Best At |
| :--- | :--- | :--- | :--- |
| `hamzenium` | `hamzenium/ViT-Deepfake-Classifier` | ViT-Base (`85.8M`) | Versatile face-swap & portrait ensemble partner (`0.9941` Photo T1, `0.8861` Video T1 AUC) |
| `community_forensics` | `buildborderless/CommunityForensics-DeepfakeDet-ViT` | ViT-Small 384 (`21.8M`) | Classic GAN & 2025 Gen-AI (`0.9997` Photo T1, **`0.9285`** Video Gen-AI, `0.7882` Wild AUC) |
| `xade` | `viktorahnstrom/xade-deepfake-detector` | EfficientNet-B4 (`18.5M`) | Clean portraits (`0.8059` Photo T2 AUC; boosts **GPT-4o** recall to `92.0%`), skipped on Video/Wild |
| `gend_ff` | `Ant-One/GenD_CLIP_L_14_FF` | CLIP ViT-L/14 (`304.0M`) | Face-swaps & Lip-Sync (**`0.9612`** Photo T3, **`0.9849`** Video Lip-Sync, `0.9226` Celeb-DF) |

### 4-Class Decision Bands & Plain-English Explainability
Rather than forcing uncertain predictions into a hard Real/Fake flip, each route uses **Option B empirical safety rails** (`<= 5%` FNR below `T_safe_real`, `<= 5%` FPR above `T_safe_fake`):
- **Real** (`score < T_safe_real`) — Safely authentic.
- **Likely Real (Inspection Requested)** (`T_safe_real <= score < T_mid`) — Leans real, near boundary.
- **Likely Fake (Inspection Requested)** (`T_mid <= score < T_safe_fake`) — Borderline suspicious; inspect evidence tabs.
- **Fake** (`score >= T_safe_fake`) — High-confidence synthetic or manipulated media.

On **Screen 5**, every verdict includes a **Quick Summary** plus two visual tabs with **"How to read this"** guides (replacing unintuitive 2D FFT plots):
1. **Visual Face Inspection:** Color-coded multi-face bounding boxes, ensemble Grad-CAM facial focus overlay, and Spatial High-Pass Forensic Residual (airbrushed skin, JPEG blocks, mouth/jaw seams).
2. **AI Jury & Details:** Per-model vote chart vs. cutoff `T`, anatomical zone focus share (with border-drift warning if `Outer Edge > 42%`), crop sharpness score, and 16-frame video suspicion timeline.

---

## 📊 Calibrated Benchmark & Safety-Band Summary

Evaluated across **`1,521` MediaPipe-verified photos** and **`600` balanced videos** (`N_FRAMES = 16`, `mean` temporal aggregation; full multi-track matrices in [`findings.md`](findings.md)):

| Modality | Route Option | Routed Model(s) | `T_safe_real` / `T_mid` / `T_safe_fake` | `ROC_AUC` | `5-Fold CV` | Notes / `2-vCPU` Speed |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Photo** | **Classic AI / GAN** *(Track 1)* | `Top-3 (Hamz+CF+XADE)` | `0.5134 / 0.5904 / 0.5904` | `0.9997` | **`99.17%`** | `99.50%` Youden Acc · `4.41s` CPU |
| **Photo** | **Modern Gen-AI** *(Track 2)* | `Top-3 (Hamz+CF+XADE)` | `0.0338 / 0.0824 / 0.3438` | `0.8571` | **`81.00%`** | `92%` GPT-4o recall · `4.41s` CPU |
| **Photo** | **Face-Swap Still** *(Track 3)* | `Pair (Hamz+GenD-FF)` | `0.3766 / 0.4140 / 0.5466` | `0.9492` | **`91.00%`** | FF++ FaceSwap / Deepfakes |
| **Photo** | **Auto / Not Sure** *(Fallback)* | `Top-4 (All 4 Models)` | `0.1388 / 0.3355 / 0.4265` | `0.9021` | **`82.97%`** | `83.37%` across `1,521` photos |
| **Video** | **Suspect Face-Swap** *(Track 1)* | `Pair (Hamz+GenD-FF)` | `0.3901 / 0.4318 / 0.5942` | `0.9438` | **`89.00%`** | Celeb-DF-v2 swaps |
| **Video** | **Suspect Full AI-Gen** *(Track 2)* | `CommunityForensics` | `0.0284 / 0.0480 / 0.3042` | `0.9285` | **`84.00%`** | Veo3/Sora/Wan2.1 · `22.60s` CPU |
| **Video** | **Suspect Lip-Sync** *(Track 3)* | `GenD-CLIP-FF` | `0.3677 / 0.4508 / 0.4762` | **`0.9849`** | **`92.00%`** | Wav2Lip/F2F/NT · `31.77s` CPU |
| **Video** | **Auto / Not Sure** *(Fallback)* | `Lean-3 (Hamz+CF+GenD)` | `0.1780 / 0.2602 / 0.4094` | `0.9158` | **`86.33%`** | `86.33%` across `600` vids |

---

## 🔬 Step-by-Step Replication (Weeks 1–3)

### Step 1 — Environment Setup
```bash
pip install -r requirements.txt

# Only needed if re-downloading datasets in Step 3 via src/download_datasets.py
pip install kagglehub pandas pyarrow requests
```
> **Kaggle Note:** Authenticate once with `~/.kaggle/kaggle.json` or `python -c "import kagglehub; kagglehub.login()"` before running `src/download_datasets.py`.

### Step 2 — Replicate Week 1: Face Extraction (`src/face_extractor.py`)
```bash
pytest -v tests/test_face_extractor.py
```
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saivashista-23/Deepfake-Detector-TL/blob/feature/24117071-SAIVASHISTA/notebooks/01_face_extraction_mediapipe.ipynb)

<details>
<summary>Quick Python API Example (<code>MediaPipeFaceExtractor</code>)</summary>

```python
from src.face_extractor import MediaPipeFaceExtractor

with MediaPipeFaceExtractor() as extractor:
    faces = extractor.extract_from_image("samples_week1_chcek/IMG-20250106-WA0010.jpg")
    video_data = extractor.extract_from_video(
        "samples_week1_chcek/001.mp4",
        num_frames=16,
        max_faces_per_frame=3,
    )
```
</details>

### Step 3 — Replicate Week 2: Benchmark Datasets & Tuning
`data/` is gitignored; download all **6 deterministic benchmark tracks** (`seed=42`, zero clip/filename overlap) with one command:
```bash
python -m src.download_datasets --tracks all
# Optional: include the 983-image wild Kaggle split (data/photos/)
python -m src.download_datasets --tracks all --include-wild
```

<details>
<summary>Dataset Composition &amp; Track Flags (<code>1,521</code> Photos + <code>600</code> Videos)</summary>

| CLI Flag | Output Directory | Composition |
| :--- | :--- | :--- |
| `photo-t1` | `data/face_photos/` | **600 portraits** (`300` FFHQ real + `300` StyleGAN fake) from `xhlulu/140k-real-and-fake-faces` |
| `photo-t2` | `data/photo_tracks/track2_genai/` | **200 portraits** (`100` FFHQ real + `100` verified `GPT-4o`, `FLUX`, `DALL-E 3`, `Midjourney`, `Aurora`, `SD3`) |
| `photo-t3` | `data/photo_tracks/track3_faceswap/` | **200 stills** (`100` real + `100` `Celeb-DF-v2` / `FF++ FaceSwap` / `Deepfakes`, disjoint from video splits) |
| `video-t1` | `data/videos/` | **300 videos** (`100` `celeb_real`, `100` `celeb_fake`, `100` `real_modern_pair`) from `reubensuju/celeb-df-v2` |
| `video-t2` | `data/videos/genai_fake/` | **100 videos** (2025 Gen-AI across `veo3`, `sora`, `veo2`, `wan2.1`, `hunyuan`, `ray2`, `alpha`, `pika`) |
| `video-t3` | `data/videos_track3/` | **200 videos** (`100` FakeAVCeleb/FF++ real + `50` Wav2Lip + `25` Face2Face + `25` NeuralTextures) |
| `wild-photos` | `data/photos/` | **983 mixed images** (`521` MediaPipe-verified faces evaluated in Track 2b) |

Then run [`notebooks/02_model_benchmarking_and_tuning.ipynb`](notebooks/02_model_benchmarking_and_tuning.ipynb) (Sections 1–7) to reproduce Round 1 → Round 2 screening, `N_FRAMES` sweeps, 5-fold CV thresholds, and simulated `2-vCPU` latency measurements.
</details>

### Step 4 — Replicate Week 3: Calibration, Explainability & Streamlit App
1. **Calibration & Demo Notebook:** Run [`notebooks/03_week3_calibration_and_e2e.ipynb`](notebooks/03_week3_calibration_and_e2e.ipynb) (Sections 1–3) to recompute the 8-route safety bands and generate visual/plain-English examples.  
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saivashista-23/Deepfake-Detector-TL/blob/feature/24117071-SAIVASHISTA-week3/notebooks/03_week3_calibration_and_e2e.ipynb)

<details>
<summary>Quick Python API Example (<code>DeepfakeDetectorRouter</code> + <code>explain_photo</code> / <code>explain_video</code>)</summary>

```python
from src import DeepfakeDetectorRouter, explain_photo, explain_video

with DeepfakeDetectorRouter(device="auto", num_threads=2, keep_models_cached=True) as router:
    photo_res = router.predict_photo("samples_week1_chcek/IMG-20250106-WA0010.jpg", route_key="auto")
    photo_exp = explain_photo(router, "samples_week1_chcek/IMG-20250106-WA0010.jpg", photo_res, explain_top_k=2)
    print(photo_res.verdict, photo_res.p_fake)
    print(photo_exp.summary)

    vid_res = router.predict_video("samples_week1_chcek/001.mp4", route_key="auto")
    vid_exp = explain_video(router, "samples_week1_chcek/001.mp4", vid_res, explain_top_k=2)
    print(vid_res.verdict, vid_res.p_fake)
```
</details>

2. **Verify Full Automated Test Suite (`54` tests passing):**
```bash
pytest -v tests/
```
3. **Launch the Guided UI:**
```bash
streamlit run apps/app.py
```

---

## 📁 Repository Structure & Documentation

```text
Deepfake-Detector-TL/
├── apps/                        # Streamlit entrypoint (apps/app.py) & UI card assets (apps/assets/)
├── deploy/                      # Container configs (Dockerfile, .dockerignore, packages.txt)
├── src/                         # Core modules: face_extractor.py, download_datasets.py,
│                                # detector.py, explainability.py, ui_shared.py
├── tests/                       # 54 automated tests (test_face_extractor, test_detector,
│                                # test_explainability, test_app)
├── notebooks/                   # Weekly Colab/Jupyter notebooks (Weeks 1, 2, 3)
├── outputs/week2/               # Saved benchmark ROC, confusion & heatmap figures
├── samples_week1_chcek/         # Lightweight local sample images & clips
├── summary_doc_files/           # Detailed weekly DOCX code summaries (Weeks 1–3)
├── .streamlit/config.toml       # Streamlit dark theme settings
├── requirements.txt             # Python dependencies
├── implementation.md            # Weekly implementation log & milestones
├── findings.md                  # Full empirical tables, error analysis & deployment notes
└── Contributing.md              # Branch & PR workflow
```

| Document | Purpose |
| :--- | :--- |
| [`implementation.md`](implementation.md) | 4-week milestone tracker, architectural locks, and technical deliverables |
| [`findings.md`](findings.md) | Full Week 1–3 empirical benchmark matrices, safety bands, cloud timings & edge cases |
| [`summary_doc_files/week1_codes_summary.docx`](summary_doc_files/week1_codes_summary.docx) | Week 1 code walkthrough (`src/face_extractor.py` & `notebooks/01_*`) |
| [`summary_doc_files/week2_codes_summary.docx`](summary_doc_files/week2_codes_summary.docx) | Week 2 code walkthrough (`src/download_datasets.py` & `notebooks/02_*`) |
| [`summary_doc_files/week3_codes_summary.docx`](summary_doc_files/week3_codes_summary.docx) | Week 3 code walkthrough (`detector.py`, `explainability.py`, `apps/app.py` & `notebooks/03_*`) |

---

## 📅 4-Week Roadmap

- [x] **Week 1 — Face Extraction & Setup:** [`src/face_extractor.py`](src/face_extractor.py), [`tests/test_face_extractor.py`](tests/test_face_extractor.py), and [`notebooks/01_face_extraction_mediapipe.ipynb`](notebooks/01_face_extraction_mediapipe.ipynb).
- [x] **Week 2 — Multi-Track Benchmarking & Routing Lock:** [`src/download_datasets.py`](src/download_datasets.py) and [`notebooks/02_model_benchmarking_and_tuning.ipynb`](notebooks/02_model_benchmarking_and_tuning.ipynb) across `1,521` photos + `600` videos (`6` tracks).
- [x] **Week 3 — Explainable Streamlit App, Calibration & Cloud Deployment:** [`src/detector.py`](src/detector.py), [`src/explainability.py`](src/explainability.py), [`src/ui_shared.py`](src/ui_shared.py), [`apps/app.py`](apps/app.py), [`notebooks/03_week3_calibration_and_e2e.ipynb`](notebooks/03_week3_calibration_and_e2e.ipynb), live [ModelScope Studio](https://modelscope.ai/studios/saivashista/ai-deepfake-detector) deployment, Linux/ViT compatibility fixes, clean `apps/` & `deploy/` layout, and `54` passing tests.
- [ ] **Week 4 — UI Upgrade, Final Evaluation Demo Video & PR Submission *(Upcoming)*:** Upgrade and polish the Streamlit UI further, finalize evaluation docs, record the 2-minute final evaluation demo video, and submit the PR to `priyanshi-717:main`.
