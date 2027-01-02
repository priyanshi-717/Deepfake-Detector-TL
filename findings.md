# Project Findings & Observations Log

> **Contributor:** `saivashista-23` (Enrollment: `24117071` — Sai Vashista)  
> **Branch:** `feature/24117071-SAIVASHISTA`

This file records week-by-week empirical findings, real-world edge cases, and tuning decisions made while building and testing the Deepfake Detector pipeline.

---

## 📅 Week 1 — MediaPipe Face Extraction (`src/face_extractor.py`)

### 1. Real-World Multi-Face & Profile Edge Case (`IMG-20250106-WA0010.jpg`)
- **Observation:** Testing the initial `blaze_face_short_range.tflite` setup with `min_detection_confidence=0.5` on a 3-person table discussion photo (`960x720`) detected only **1 of 3 faces** (left foreground subject at `conf=0.522`), missing the middle subject (smaller/further back) and right subject (side profile).
- **Root Cause:** `blaze_face_short_range` is tuned for close-range portraits within ~2 meters, and `0.5` confidence filtered out mid-range/angled faces.
- **Change Made:**
  - Updated `min_detection_confidence` default from `0.5` → `0.35` → **`0.40`** based on real-world edge-case testing (`IMG-20250106-WA0010.jpg` side profile at `0.450`, balanced against false positives below `0.38` seen in `.mkv` testing).
  - Switched default model from `blaze_face_short_range.tflite` (2m, `128×128`) to **`blaze_face_full_range.tflite`** (5m, `192×192`, hosted at `litert-community/MediaPipe-FaceDetector-BlazeFace-Full-Range` on HuggingFace) after MediaPipe's GCS bucket returned `404` for `full_range_sparse`.
  - Kept `min_face_size=20` so mid-range group faces are captured while tiny distant background bystanders continue to be filtered out.

### 2. Background Bystanders & Speed on Video (`001.mp4` & `2026-11-14_17-24-48.mkv`)
- **Observation (`001.mp4`):** On FaceForensics++ `001.mp4` (news reporter in foreground with distant pedestrians at a bus stop), `MediaPipeFaceExtractor` detected the foreground reporter cleanly across **`16 / 16`** sampled frames (`conf=0.87–0.94`, `sharpness=67–103`) and ignored the tiny background pedestrians.
- **Observation (`2026-11-14_17-24-48.mkv`, 60 fps):** High-FPS/high-resolution `.mkv` clips take noticeably longer because of Colab upload time, `_SEQUENTIAL_SCAN_THRESHOLD = 500` scanning all frames sequentially, and full-res RGB conversion. Also saw 2 non-face false positives at `conf=0.36` and `0.37` when threshold was `0.35`, confirming `0.40` is a better floor.
- **Takeaway & Week 3 Plan:** Keep `min_face_size=20` and `min_detection_confidence=0.40` for Week 1. In **Week 3** (Streamlit app), optimize `_SEQUENTIAL_SCAN_THRESHOLD` / frame downscaling and enforce upload size/duration caps for free CPU hosting.

---

## 📅 Week 2 — Image Model Benchmarking & `N_FRAMES` Parameter Tuning

### 1. Why Fine-Tuning Pre-Trained Deepfake Models on Local Data Is Unnecessary
- **Decision & Plan Update:** Because our candidate HuggingFace models are **already pre-trained specifically for deepfake detection** (rather than generic ImageNet backbones), blindly fine-tuning their weights on a single dataset is unnecessary and risks overfitting to one dataset's compression/style while hurting cross-dataset generalization.
- **Updated Strategy:** Evaluate candidate pre-trained deepfake detectors off-the-shelf (plus an ensemble check) on **`xhlulu/140k-real-and-fake-faces`** (clean human face photos) and our combined **`Celeb-DF-v2` + `2025 Gen-AI`** video suite (classic face-swaps plus modern generative AI human-face videos), and focus tuning on **inference parameters**:
  - `N_FRAMES` (`8`, `16`, `24`, `32`) — accuracy vs. latency trade-off
  - Video score aggregation (`mean`, `top-k mean`, `90th percentile`, `sharpness-weighted mean`, `majority vote`)
  - Real/Fake decision threshold (ROC/F1 calibration)

### 2. Reproducible Benchmark Dataset Setup & `data/photos/` Quality Audit
- **Audit of `saurabhbagchi/deepfake-image-detection` (`data/photos/`, 983 files):** Manual inspection of images inside `data/photos/` revealed that despite its title, it is a **mixed general AI-vs-Real image dataset** containing animals (`test/real/5000.jpg` monkey, `5003.jpg` deer), paintings (`5002.jpg` tree), low-res blurry wide-angle crowd shots (`5001.jpg`), and stylized/surreal AI art (`test/fake/0.jpg`, `1.jpg`), alongside only occasional photorealistic AI human photos (`Sample_fake_images/fake/IMG-20250106-WA0010.jpg`). Feeding upscaled tiny crowd faces or fantasy art to human-face deepfake detectors distorts evaluation.
- **Clean Human-Face Photo Dataset Decision (`data/face_photos/`):** Added a clean, balanced, deterministic subset (`seed=42`, `0` errors) of **600 crisp 256×256 human face portraits (`16.51 MB` total)** from the `test` split of **`xhlulu/140k-real-and-fake-faces`** via `kagglehub`:
  - `real`: `300` authentic human faces (`FFHQ`, `8.34 MB`)
  - `fake`: `300` synthetic AI human faces (`StyleGAN`, `8.17 MB`)
  *(Keeping `data/photos/` on disk only for qualitative out-of-domain checks such as `Sample_fake_images/`.)*
- **Video Dataset Decision (`data/videos/`):** Earlier FaceForensics++ subsets (`ff-c23`) are heavily compressed legacy face-swaps that are too easy compared to modern synthesis. To evaluate against both hard classic face-swaps and 2025–2026 text-to-video generators without multi-gigabyte overhead, we replaced `data/videos/` with a balanced, `MediaPipe`-verified **400 `.mp4` video benchmark (`750.06 MB` total)**:
  - `celeb_real`: `100` real celebrity videos (`173.48 MB`) sampled deterministically (`seed=42`) from the official `reubensuju/celeb-df-v2` test split (`List_of_testing_videos.txt`)
  - `celeb_fake`: `100` fake face-swap videos (`146.12 MB`) sampled deterministically (`seed=42`) from the official `reubensuju/celeb-df-v2` test split (`List_of_testing_videos.txt`)
  - `real_modern_pair`: `100` real reference videos (`189.19 MB`) combining the remaining `78` official `Celeb-DF-v2` test real clips plus `22` non-overlapping `YouTube-real` clips
  - `genai_fake`: `100` `MediaPipe`-verified human-face (`>= 2` sampled frames with faces) 2025 Gen-AI clips (`241.27 MB`, manifest in `data/videos/genai_manifest.csv`) from `Rapidata/text-2-video-human-preferences-{veo3, veo2}` across 9 generators (`veo3`: 14, `pika2.2`: 12, `pika`: 12, `hunyuan`: 11, `alpha`: 11, `ray2`: 11, `sora`: 10, `veo2`: 10, `wan2.1`: 9)

### 3. Deployment Platform & Round 1 → Round 2 Model Pivot (Empirical Screening)
- **Public Deployment Platform Decision:** Deploy the Streamlit app on **HuggingFace Spaces** (`sdk: streamlit`, **16 GB RAM, 2 vCPU, 50 GB disk** free tier) instead of Streamlit Community Cloud (~1 GB RAM). This comfortably supports ensemble inference without OOM issues while keeping 2-vCPU latency benchmarking critical for video speed.
- **Round 1 Screening Results (`data/face_photos/`, 600 crisp human faces, `thresh=0.50`):**
  We initially benchmarked 4 candidate detectors (`yermandy/GenD_CLIP_L_14`, `yermandy/GenD_PE_L`, `Purnachander-Konda/deepfake-detection-swin`, `prithivMLmods/Deepfake-Detect-Siglip2`; noting `GenD` required `GenD(cfg)` + `safetensors.torch.load_file` due to `transformers 5.27.1` `meta`-device defaults). Empirical testing showed they performed poorly on human-face deepfake photos:

  | Round 1 Model / Ensemble | Accuracy | Precision | Recall | F1 | ROC-AUC | Observation |
  | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
  | `GenD-CLIP-L14` (`yermandy/GenD_CLIP_L_14`) | `0.6450` | `0.7081` | `0.4933` | `0.5815` | `0.6751` | Best in Round 1, still too low (`~64.5%`) |
  | `GenD-PE-L` (`yermandy/GenD_PE_L`) | `0.5883` | `0.5898` | `0.5800` | `0.5849` | `0.6100` | Weak cross-domain face generalization |
  | `Swin` (`Purnachander-Konda/deepfake-detection-swin`) | `0.5617` | `0.5383` | `0.8667` | `0.6641` | `0.5903` | High false positives (`223/300` real flagged Fake) |
  | `SigLIP2` (`prithivMLmods/Deepfake-Detect-Siglip2`) | `0.4833` | `0.0000` | `0.0000` | `0.0000` | `0.4287` | Missed `300/300` fake faces (`0` caught) |
  | `Ensemble (Mean All 4)` | `0.6233` | `0.6581` | `0.5133` | `0.5768` | `0.6764` | Insufficient for reliable deployment |

  ![Week 2 Round 1 Benchmark Results](summary_doc_files/week2_round1_benchmark.jpg)

- **Pivot Decision (Round 2 Face & Gen-AI Specialist Suite):** Replaced the weak Round 1 candidates with 4 open, non-gated HuggingFace models combining **OpenForensics face specialists**, **CVPR 2025 cross-generator forensics**, and an **EfficientNet-B4 CNN face detector** (diverse ViT / ViT-Small / DeiT / EfficientNet-B4 backbones, feasible on GPU & 2-vCPU hosting):
  1. **`hamzenium/ViT-Deepfake-Classifier`** *(`google/vit-base-patch16-224-in21k` — fine-tuned on OpenForensics faces)*
  2. **`buildborderless/CommunityForensics-DeepfakeDet-ViT`** *(`ViT-Small 384`, CVPR 2025 Community Forensics — trained on 2.7M images across 4,803 generators)*
  3. **`sakshamkr1/deitfake-v2`** *(`facebook/deit-base-patch16-224` — progressive fine-tune on OpenForensics faces)*
  4. **`viktorahnstrom/xade-deepfake-detector`** *(`EfficientNet-B4` CNN — trained on mixed StyleGAN, CIPLAB, FF++, and Celeb-DF faces)*
- **Ensemble & Final Selection Plan:** Benchmark all 4 Round 2 models individually, top-2 ensembles, and the full 4-model ensemble on `data/face_photos/` (comparing `MediaPipe`-cropped vs. uncropped `256×256` portraits) and `data/videos/` (`400`-video `Celeb-DF-v2` + `2025 Gen-AI` benchmark), measuring accuracy/AUC, ROC threshold calibration, and 2-vCPU runtime latency before locking the deployment configuration.

### 4. Round 2 Photo & Video Benchmark Findings (Sections 3 & 4)
- **600-Photo Human-Face Benchmark (`data/face_photos/`, `MediaPipe`-cropped, `600/600` faces kept in `28.5s`, `thresh=0.50`):**

  | Model / Ensemble | Crop Acc | Raw Acc | Prec (Crop) | Rec (Crop) | F1 (Crop) | Crop AUC | Raw AUC |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `Ensemble (Top-2: CommunityForensics + XADE-EffNetB4)` | **`0.9867`** | — | `0.9740` | **`1.0000`** | **`0.9868`** | **`0.9999`** | — |
  | `Ensemble (Mean All 4)` | `0.9800` | — | `0.9645` | `0.9967` | `0.9803` | `0.9997` | — |
  | `CommunityForensics` (`ViT-Small 384`) | `0.9583` | `0.9583` | `0.9231` | **`1.0000`** | `0.9600` | `0.9997` | `0.9997` |
  | `XADE-EffNetB4` (`EfficientNet-B4`) | `0.9783` | **`0.9917`** | **`0.9864`** | `0.9700` | `0.9782` | `0.9965` | **`0.9994`** |
  | `ViT-Hamzenium` (`ViT-Base`) | `0.9600` | `0.9867` | `0.9792` | `0.9400` | `0.9592` | `0.9941` | `0.9971` |
  | `DeiT-Fake-v2` (`DeiT-Base`) | `0.5267` | `0.5183` | `0.5152` | `0.9067` | `0.6570` | `0.6343` | `0.5914` |

  - Three of the four models (`CommunityForensics`, `XADE-EffNetB4`, `ViT-Hamzenium`) achieved **`> 0.994` ROC-AUC**, while `Top-2` reached **`98.67%` Accuracy (`0.9999` AUC, `100%` Recall)**. `DeiT-Fake-v2` degraded sharply on unseen StyleGAN faces (`0.6343` AUC).

- **400-Video Benchmark (`data/videos/`, `400/400` kept, `11,950` face crops in `244.2s`, baseline `N_FRAMES=16, Agg='mean', thresh=0.50`):**

  | Model / Ensemble | Overall `ROC_AUC` | `Celeb-DF` `AUC` (Track A) | `2025 Gen-AI` `AUC` (Track B) | `Acc` (@`0.50`) | `Prec` (@`0.50`) | `Rec` (@`0.50`) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`Ensemble (Top-2: ViT-Hamzenium + CommunityForensics)`** | **`0.8909`** | **`0.8928`** | **`0.8871`** | `0.5600` | **`1.0000`** | `0.1200` |
  | `ViT-Hamzenium` | `0.8231` | **`0.8941`** | `0.7684` | `0.5925` | `0.7342` | `0.2900` |
  | `CommunityForensics` *(best `N=8, mean`: `0.7720` / `0.9393` GenAI)* | `0.7656` | `0.6023` | **`0.9320`** | `0.6150` | `0.9600` | `0.2400` |
  | `Ensemble (Mean All 4)` *(best `32, maj`: `0.8291`)* | `0.7438` | `0.8564` | `0.6296` | `0.7000` | `0.8509` | `0.4850` |
  | `XADE-EffNetB4` *(best `24, p90`: `0.6718`)* | `0.6279` | `0.7021` | `0.5569` | `0.5050` | `0.5027` | `0.9200` |
  | `DeiT-Fake-v2` *(best `24, maj`: `0.3836`)* | `0.3678` | `0.4840` | `0.2540` | `0.3950` | `0.4271` | `0.6150` |

- **Key Analytical Insights:**
  1. **Why `Ensemble (Top-2: ViT-Hamzenium + CommunityForensics)` Outperformed Everything (`0.8909` Overall AUC):** The two models exhibit strong complementary specialization. `ViT-Hamzenium` leads on classic face-swaps (`Celeb-DF-v2`: `0.8941` AUC vs. `0.7684` on `2025 Gen-AI`), whereas `CommunityForensics` (`22M` params) excels on modern **`2025 Gen-AI`** synthesis (`0.9320` AUC @ `16` / **`0.9393` AUC @ `8`** across Veo3, Sora, Veo2, Wan2.1, Pika, Ray2, Hunyuan, and Alpha, with only `2/200` real false alarms) while scoring lower on face-swaps (`0.6023`–`0.6124`). Averaging them achieves high separation across **both** domains (`TrackA=0.8928`, `TrackB=0.8871`, **Overall `0.8909`**, `+0.0678` above the best single model) using only `~108M` total parameters (`ViT-Base 86M + ViT-Small 22M`).
  2. **Why `DeiT-Fake-v2` Must Be Excluded & Why `0.50` Accuracy Is Misleading:** `DeiT-Fake-v2` failed both photos (`0.6343` AUC) and videos (`0.3678` AUC; inverted `0.2540` on 2025 Gen-AI, flagging `158/200` real videos as fake). Meanwhile, `XADE-EffNetB4` was strong on static photos (`0.9965` AUC) but biased high on videos (`195/200` real videos flagged fake at `0.50`, `0.6279` AUC). Consequently, `Ensemble (Mean All 4)` appeared higher in uncalibrated `Acc@0.50` (`0.7000`) only because `XADE` shifted probabilities upward, whereas its true ranking separation (`0.7438` AUC) is far worse than `Top-2`'s `0.8909` AUC. Because `ViT-Hamzenium` and `CommunityForensics` output conservative `< 0.50` video probabilities (`Top-2` had `Precision=1.0000` with `0/200` real false positives at `0.50`, `Recall=0.1200`), **separate Photo vs. Video threshold calibration** is required (Section 5A).
  3. **`N_FRAMES` & Aggregation Selection (`ViT-Hamzenium` Sweep):** **`N_FRAMES = 16`** with **`mean`** achieved the highest Overall `ROC_AUC` (`0.8231`; `8` frames gave `0.8107`, while `24` and `32` frames yielded no gain at `0.8107` / `0.8153` and `1.5×–2×` higher runtime). `p90` raised `Acc@0.50` (`0.6375`) at a slight AUC cost (`0.8069`), while `majority_vote` collapsed on `2025 Gen-AI` (`0.4533` Track B AUC) because sub-`0.50` frame probabilities were binarized to zero before averaging.
### 5. ROC Threshold Calibration, `2-vCPU` Latency & Week 2 Final Lock (Sections 5A & 5B)
- **Why Separate Photo vs. Video Thresholds Are Essential:** Crisp static portraits (`data/face_photos/`) score near `0.95–1.00` when fake, whereas compressed/moving video frames (`data/videos/`) shift `ViT-Hamzenium` and `CommunityForensics` probabilities downward (`< 0.50` even on true fakes). Using ROC Youden's J (`argmax(TPR - FPR)`) validated with **5-fold Stratified Cross-Validation**:

  | Model / Ensemble | Photo `Youden_T` | Photo Acc (`0.50 → Tuned`) | Photo `F1` | Photo `CV5 Acc` | Video `Youden_T` | Video Acc (`0.50 → Tuned`) | Video `F1` | Video `CV5 Acc` | `Celeb` / `GenAI` Acc |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`Top-3` (`Hamz + CF + XADE`)** | **`0.5904`** | `0.9933 →` **`0.9950`** | `0.9950` | `0.9917` | **`0.3260`** | `0.6550 →` **`0.8425`** | **`0.8489`** | **`0.8300`** | **`84.0%` / `84.5%`** |
  | **`Top-2` (`Hamz + CF`)** | `0.5118` | `0.9883 → 0.9933` | `0.9934` | `0.9900` | `0.1112` | `0.5600 → 0.8325` | `0.8424` | `0.8200` | `84.0%` / `82.5%` |
  | `CommunityForensics` *(Track B / Gen-AI Specialist)* | `0.9987` | `0.9583 →` **`0.9967`** | **`0.9967`** | **`0.9950`** | `0.0656` | `0.6150 → 0.7225` | `0.6908` | `0.7025` | `58.5%` / `86.0%` |
  | `ViT-Hamzenium` *(Track A / Face-Swap Specialist)* | `0.2396` | `0.9600 → 0.9667` | `0.9663` | `0.9650` | `0.0901` | `0.5925 → 0.7950` | `0.8057` | `0.7725` | `83.0%` / `76.0%` |
  | `XADE-EffNetB4` | `0.4508` | `0.9783 → 0.9850` | `0.9850` | `0.9833` | `0.7801` | `0.5050 → 0.6375` | `0.5566` | `0.6275` | `67.5%` / `60.0%` |

- **Calibrated Confusion Matrices (`TN / FP / FN / TP`):**
  - `Top-3 Photos (T=0.5904)`: `TN=298, FP=2, FN=1, TP=299` (`0.67%` FPR) | `Top-2 Photos (T=0.5118)`: `TN=296, FP=4, FN=0, TP=300`
  - `Top-3 Videos (T=0.3260)`: `TN=160, FP=40, FN=23, TP=177` (`20.0%` FPR, `88.5%` Recall) | `Top-2 Videos (T=0.1112)`: `TN=154, FP=46, FN=21, TP=179`
  - *High-confidence guard (`FPR <= 5%`):* `Top-3` `FPR5_T=0.4812` on video (`0.4000` recall) and `0.4882` on photo (`1.0000` recall) gives a clean **3-zone confidence signal** (`Likely Real` / `Suspicious` / `High-Confidence Fake`) for Week 3.

- **Simulated `2-vCPU` CPU-Only Benchmark (`torch.set_num_threads(2)`, HuggingFace Spaces Feasibility):**
  - **Resident RAM (all 3 finalist models on CPU):** **`1187.9 MB`** out of **`16,384 MB`** (`< 8%` of HF Spaces RAM); total load time = **`6.08s`** (`ViT-Hamzenium` `2.36s`, `CommunityForensics` `1.43s`, `XADE-EffNetB4` `2.29s`).
  - **MediaPipe CPU Extraction:** `0.174s` (1 photo), `1.241s` (1 `16`-frame video).
  - **End-to-End `2-vCPU` Runtime (`MediaPipe + PyTorch`):**
    - `Top-3 Ensemble (126.1M params)`: **`4.41s`** (1 photo) | **`60.13s`** (16-frame video)
    - `Top-2 Ensemble (107.6M params)`: **`3.25s`** (1 photo) | **`43.98s`** (16-frame video)
    - `Fast Single — CommunityForensics (21.8M, 384×384)`: **`1.71s`** (1 photo) | **`22.60s`** (16-frame video)
    - `Fast Single — ViT-Hamzenium (85.8M, 224×224)`: **`1.71s`** (1 photo) | **`22.62s`** (16-frame video)

- **Initial Week 2 Routing Lock (Before Track 3 & Unified Matrix — Replaced by Section 6/7 Final Lock Below):**
  1. **Fixed Video Sampling (No User Framerate Toggle):** **`N_FRAMES = 16`** fixed, temporal aggregation = **`mean`** (removed frame-count/framerate toggles so results match our calibrated pipeline consistently).
  2. **Photo Upload (Prior 3-Track Lock):** **`Top-3 Ensemble`** (`PHOTO_T = 0.5904`, **`99.50%` Acc** on 600 FFHQ/StyleGAN photos, **`~4.41s`** on `2 vCPU`).
  3. **Video Upload (Prior 2-Track Router):** `Auto` (`Top-3`, `T=0.3260`), `Suspect Face-Swap` (`ViT-Hamzenium`, `T=0.1331`, `0.8941` AUC), `Suspect Full AI-Generated` (`CommunityForensics`, `T=0.0780`, `0.9320` AUC — `92.9%` Veo3, `90.0%` Veo2, `80.0%` Sora, `100%` Wan2.1/Pika/Alpha).
  *(Note: `DeiT-Fake-v2` dropped from deployment.)*

### 6. Track 3 Expansion (`GenD-CLIP-FF`) & Unified 6-Track Evaluation (`1,521` Photos + `600` Videos — Sections 6 & 7)
- **Track 3 Video Benchmark (`data/videos_track3/`, `200` videos: `100` Real + `50` `FakeAVCeleb Wav2Lip` + `25` `FF++ Face2Face` + `25` `FF++ NeuralTextures`, `N_FRAMES = 16, mean`, Section 6):**
  - Testing the prior `Top-3` (`Hamz + CF + XADE`) on lip-sync/reenactment exposed a blind spot (`0.6090` AUC, `56.5%` Acc at global `0.3260`).
  - Added **`Ant-One/GenD_CLIP_L_14_FF`** (`CLIP ViT-L/14` + hyperspherical linear head trained specifically on FaceForensics++ manipulation tracks, `304.0M` params, `1159.6 MB`): scored **`0.9849` ROC-AUC**, **`94.00%` Acc** (`T=0.4508`, `91.0%` Recall, `0.9381` F1, **`3.0%` FPR** [`TN=97 FP=3 FN=9 TP=91`], `92.00%` 5-fold CV; **`0.9738` Wav2Lip AUC**, `1.0000` Face2Face, `0.9920` NeuralTextures) in **`31.77s` total on simulated `2 vCPU`** (`30.80s` scoring + `0.98s` MediaPipe, process RSS **`1785.8 MB`**).
- **Photo Track 2 & Track 3 Dataset Expansion (`+400` clean portraits + `521` wild `data/photos/` faces):**
  - **`Photo T2 (Modern Gen-AI, 200)` (`data/photo_tracks/track2_genai/`):** `100` non-overlapping FFHQ `valid/real` portraits vs. `100` `MediaPipe`-verified photorealistic Gen-AI portraits from Rapidata shards (`4o-26-3-25`: 25, `flux`: 20, `dalle-3`: 16, `mj`: 15, `aurora-20-1-25`: 10, `flux-1.1-pro`: 7, `flux-1-pro`: 6, `stable-diffusion-3`: 1).
  - **`Photo T2b (Wild data/photos/, 521)`:** Scanning all `983` files in `data/photos/` with `MediaPipeFaceExtractor` (`min_detection_confidence=0.4`) kept **`521` face images** (`5/5` `Sample_fake_images/fake`, `50/110` `test/real`, `222/389` `test/fake`, `156/326` `train/real`, `88/153` `train/fake`) while skipping `462` non-face images (animals, trees, landscapes).
  - **`Photo T3 (Face-Swap Stills, 200)` (`data/photo_tracks/track3_faceswap/`):** `100` middle-third frames from unused `Celeb-DF-v2` + `FF++_C23 original` clips vs. `100` unused `Celeb-synthesis` (`50`) + `FF++ FaceSwap` (`25`) + `Deepfakes` (`25`) with zero clip/filename overlap against `data/videos/` or `data/videos_track3/`.
- **Section 7 Unified Multi-Track Matrix (`ROC_AUC` / `5-Fold CV Accuracy`, `N_FRAMES = 16, mean`):**

  | Candidate / Ensemble | Photo T1 (`600`) | Photo T2 (`200`) | Photo T2b Wild (`521`) | Photo T3 (`200`) | ALL PHOTOS (`1,521`) | Video T1 (`200`) | Video T2 (`200`) | Video T3 (`200`) | ALL VIDEOS (`600`) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `ViT-Hamzenium` (`85.8M`) | `0.9941` / `96.5%` | `0.6198` / `61.5%` | `0.6028` / `60.3%` | `0.7608` / `72.0%` | `0.8255` / `75.3%` | `0.8861` / `83.5%` | `0.7547` / `76.0%` | `0.6440` / `61.0%` | `0.7444` / `69.8%` |
  | `CommunityForensics` (`21.8M`) | **`0.9997`** / **`99.5%`** | `0.6969` / `63.0%` | **`0.7882`** / **`72.6%`** | `0.5765` / `53.5%` | **`0.8266`** / **`75.5%`** | `0.5824` / `55.0%` | **`0.9285`** / **`84.0%`** | `0.6506` / `61.5%` | `0.7217` / `67.0%` |
  | `XADE-EffNetB4` (`18.5M`) | `0.9965` / `98.3%` | **`0.8059`** / **`71.5%`** | `0.4859` / `45.7%` | `0.6235` / `56.5%` | `0.7870` / `69.7%` | `0.7029` / `65.0%` | `0.5610` / `60.0%` | `0.4827` / `45.0%` | `0.5745` / `56.8%` |
  | `GenD-CLIP-FF` (`304.0M`) | `0.6132` / `60.5%` | `0.6668` / `64.5%` | `0.6883` / `63.7%` | **`0.9612`** / `87.5%` | `0.7083` / `64.6%` | `0.9226` / `81.0%` | `0.7608` / `73.5%` | **`0.9849`** / **`92.0%`** | `0.8985` / `81.5%` |
  | `Top-3 (Hamz+CF+XADE)` | `0.9997` / `99.2%` | **`0.8571`** / `81.0%` | `0.7459` / `69.9%` | `0.7702` / `72.0%` | `0.8869` / `79.8%` | `0.8887` / `82.0%` | `0.8701` / `82.0%` | `0.6090` / `57.5%` | `0.7844` / `74.5%` |
  | `Lean-3 (Hamz+CF+GenD-FF)` | `0.9978` / `97.0%` | `0.7319` / `65.5%` | **`0.8023`** / **`72.9%`** | `0.9470` / `90.5%` | `0.8932` / `80.7%` | `0.9389` / `88.0%` | **`0.8924`** / **`83.0%`** | `0.9660` / `91.0%` | **`0.9158`** / **`86.3%`** |
  | `Pair (Hamz+GenD-FF)` | `0.9690` / `96.2%` | `0.6647` / `63.5%` | `0.6860` / `65.5%` | `0.9492` / **`91.0%`** | `0.8441` / `77.8%` | **`0.9438`** / **`89.0%`** | `0.7531` / `75.5%` | `0.9745` / `91.5%` | `0.8829` / `82.2%` |
  | `Top-4 (All 4 Models)` | **`0.9999`** / `99.3%` | `0.8476` / **`82.5%`** | `0.7656` / `70.5%` | `0.9467` / `89.0%` | **`0.9021`** / **`83.0%`** | `0.9420` / `87.5%` | `0.8830` / `80.0%` | `0.9523` / `89.5%` | `0.9081` / `83.8%` |

- **Key Diagnostic Findings from Section 7:**
  1. **No single 3-model ensemble wins every track:** `XADE-EffNetB4` boosts clean Gen-AI photos (`Top-3` hits **`92.0%` GPT-4o `4o-26-3-25`** recall vs. `48.0%` without it) and StyleGAN (`99.5%`), but drops to `0.4859` AUC on wild diffusion (`data/photos/`) and `0.5745` across all videos. Meanwhile `GenD-CLIP-FF` dominates face-swaps (`100%` FF++ `FaceSwap` & `Deepfakes` stills; `0.9226` Celeb-DF video) and lip-sync (`0.9849`), raising All-Videos AUC from `0.7844` (`Top-3`) to **`0.9158` (`Lean-3`)**.
  2. **Wild `data/photos/` edge case:** `wild_sample_fake` (`5` re-compressed WhatsApp AI photos) remained near `0%–20%` recall even at calibrated thresholds (`Section 7E`), confirming extreme social-media recompression as a known limitation.

- **Final Locked Track-Routed Architecture (Approved for Week 3 Streamlit UI):**
  *Fixed Video Sampling: **`N_FRAMES = 16`**, temporal aggregation = **`mean`** (no framerate toggle).*

  | Modality | UI Detection-Target Option | Routed Model(s) | Calibrated `Youden_T` | Benchmark `ROC_AUC` / `CV5 Acc` |
  | :--- | :--- | :--- | :---: | :---: |
  | **Photo** | **Classic AI / GAN Faces** *(Track 1)* | `Top-3 (Hamz+CF+XADE)` | `0.5904` | `0.9997` / `99.17%` *(99.50% Youden, `4.41s` CPU)* |
  | **Photo** | **Modern Gen-AI Portrait** *(Track 2)* | `Top-3 (Hamz+CF+XADE)` | `0.0824` | `0.8571` / `81.00%` *(92% GPT-4o recall, `4.41s` CPU)* |
  | **Photo** | **Face-Swap Still** *(Track 3)* | `Pair (Hamz+GenD-FF)` | `0.4140` | `0.9492` / `91.00%` |
  | **Photo** | **Auto / Not Sure** *(All Photos Fallback)* | `Top-4 (All 4 Models)` | `0.3355` | `0.9021` / `82.97%` *(83.37% Youden, `1,521` imgs)* |
  | **Video** | **Suspect Face-Swap** *(Track 1)* | `Pair (Hamz+GenD-FF)` | `0.4318` | `0.9438` / `89.00%` |
  | **Video** | **Suspect Full AI-Generated** *(Track 2)* | `CommunityForensics` | `0.0480` | `0.9285` / `84.00%` *(`22.60s` on 2-vCPU)* |
  | **Video** | **Suspect Lip-Sync / Reenactment** *(Track 3)* | `GenD-CLIP-FF` | `0.4508` | `0.9849` / `92.00%` *(94.0% Youden, `31.77s` on 2-vCPU)* |
  | **Video** | **Auto / Not Sure** *(All Videos Fallback)* | `Lean-3 (Hamz+CF+GenD-FF)` | `0.2602` | `0.9158` / `86.33%` *(86.50% Youden, `600` vids)* |

## 📅 Week 3 — Empirical Safety-Band Calibration, Explainability & 5-Screen Streamlit App

### 1. 4-Class Option B Safety-Band Calibration (`notebooks/03_week3_calibration_and_e2e.ipynb`, Section 2)
- Instead of exposing a brittle binary cutoff alone, we implemented `compute_option_b_band` in `notebooks/03_week3_calibration_and_e2e.ipynb` (Section 1) and encoded the resulting 4-class decision zones (`Real`, `Likely Real (Inspection Requested)`, `Likely Fake (Inspection Requested)`, `Fake`) in `ROUTE_SPECS` / `classify_score` ([`src/detector.py`](src/detector.py)).
- Lower (`T_safe_real`) and upper (`T_safe_fake`) safety rails target **`<= 5% FNR` below `T_safe_real`** and **`<= 5% FPR` above `T_safe_fake`** around the calibrated Youden threshold `T_mid`:

  | Route | Ensemble | `N` | `T_safe_real` | `T_mid` | `T_safe_fake` | `ROC_AUC` | `Acc @ T_mid` | `FNR (< Real)` | `FPR (> Fake)` | `Inspection Rate` |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `photo/classic_gan` | `Top-3 (Hamz+CF+XADE)` | `600` | `0.5134` | `0.5904` | `0.5904` | `0.9997` | `0.9950` | `0.0033` | `0.0067` | `0.0017` |
  | `photo/modern_genai` | `Top-3 (Hamz+CF+XADE)` | `200` | `0.0338` | `0.0824` | `0.3438` | `0.8571` | `0.8100` | `0.0500` | `0.0300` | `0.5250` |
  | `photo/face_swap` | `Pair (Hamz+GenD-FF)` | `200` | `0.3766` | `0.4140` | `0.5466` | `0.9492` | `0.9150` | `0.0500` | `0.0500` | `0.2600` |
  | `photo/auto` | `Top-4 (All 4 Models)` | `1,521` | `0.1388` | `0.3355` | `0.4265` | `0.9021` | `0.8337` | `0.0479` | `0.0496` | `0.3833` |
  | `video/face_swap` | `Pair (Hamz+GenD-FF)` | `200` | `0.3901` | `0.4318` | `0.5942` | `0.9438` | `0.8950` | `0.0500` | `0.0500` | `0.1950` |
  | `video/genai` | `CommunityForensics` | `200` | `0.0284` | `0.0480` | `0.3042` | `0.9285` | `0.8600` | `0.0400` | `0.0500` | `0.3000` |
  | `video/lip_sync` | `GenD-CLIP-FF` | `200` | `0.3677` | `0.4508` | `0.4762` | `0.9849` | `0.9350` | `0.0500` | `0.0300` | `0.0600` |
  | `video/auto` | `Lean-3 (Hamz+CF+GenD-FF)` | `600` | `0.1780` | `0.2602` | `0.4094` | `0.9158` | `0.8633` | `0.0500` | `0.0467` | `0.3817` |

- Extraction & calibration pass timings on local RTX 4060 GPU: `1,521` photo faces extracted in `66.2s` and scored in `185.3s`; `600` videos yielded `9,176` face crops (`N_FRAMES = 16` target) scored across `Lean-3` in `853.4s`.

### 2. Human-Intuitive Explainability Design (`src/explainability.py`)
- **Removed 2D FFT plots:** Testing showed raw 2D Fourier magnitude spectra were unintuitive for non-technical users. Replaced FFT with:
  1. **Annotated Multi-Face Boxes** (`annotate_faces`) color-coded by 4-tier verdict.
  2. **Ensemble Facial Sensitivity Overlay** (`compute_ensemble_cam`, `overlay_heatmap`) masking low-activation skin below `activation_floor=0.22`.
  3. **Spatial High-Pass Forensic Residual** (`compute_forensic_residual`) highlighting unnatural smooth AI skin, JPEG/WhatsApp blocking, and mouth/jaw blending seams directly over face geometry.
  4. **Anatomical Zone Focus + Clarity Tiers + Jury Consensus** (`compute_zone_shares`, `assess_face_clarity`, `build_model_jury`, `summarize_explanation`) flagging border drift (`Outer Edge / Background > 42%`) and blurry crops (`sharpness < 20.0`).
- **Notebook Verification Examples (`notebooks/03_week3_calibration_and_e2e.ipynb`, Section 3):**
  - StyleGAN Portrait (`00QKZTHTLF.jpg`, `Classic AI / GAN Faces`): **`Fake`** (`98.2%`, unanimous `3/3`, `sharpness 373.8`).
  - Group Photo (`IMG-20250106-WA0010.jpg`, `Auto`): **`Likely Fake (Inspection Requested)`** (`36.8%`, `Split Jury (2/4 flagged)` where `XADE-EffNetB4` scored `96%` vs. `CommunityForensics` `0%`, `sharpness 4.6`, `59%` outer border focus).
  - Lip-Sync Video (`fav_wav2lip_id00020_00206_id00018_wavtolip.mp4`, `Lip-Sync`): **`Fake`** (`93.7%`, `16/16` sampled frames suspicious, peaking at frame `#39` at `1.56s`, `68%` face focus).

### 3. 5-Screen Guided Wizard UI (`apps/app.py` & `src/ui_shared.py`)
- Replaced a dense single-page dashboard with 5 isolated wizard screens (`1. Media Type` → `2. Upload Media` → `3. Suspect Type` → `4. Scan` → `5. Verdict`) plus plain-English **How to read this** guides across two verdict tabs (**Visual Face Inspection** and **AI Jury & Details**).
- Added mobile EXIF auto-orientation (`_open_rgb_with_exif`), background thread-safe warmup (`WarmupHandle` + `@st.cache_resource`), active scan protection (hiding `Refresh Warmup Status` on Screen 4 + `active_scan_id` deduplication), and full-face `object-fit: contain` Screen 1 preview cards (`apps/assets/photo_card.jpg`, `apps/assets/video_card.gif`).

### 4. Public Cloud Deployment on ModelScope Studios
- **Why ModelScope Studios:** Hugging Face Spaces Docker/custom CPU hardware required paid `PRO` (and `ZeroGPU` required `> 30`-day account age), while free alternatives (`ClawCloud Run` unreachable, `Vercel Hobby` `500 MB` limit) could not fit PyTorch + 4 detectors. **ModelScope Studios** (`https://modelscope.ai/studios/saivashista/ai-deepfake-detector`) provides **`Free CPU, allocated on demand` (`2 vCPU / 16 GB RAM`)** with native Streamlit hosting, while [`deploy/Dockerfile`](deploy/Dockerfile), [`deploy/.dockerignore`](deploy/.dockerignore), and [`deploy/packages.txt`](deploy/packages.txt) preserve portable container builds.
- **Moderation Filter Adjustment:** ModelScope's frontend content filter replaced blocks containing `Deepfake` / `Split Jury` / `Unanimous` with a Chinese disclaimer banner; ModelScope-only display copy uses **AI Media Authenticity Detector** and neutral model-alignment wording while keeping `AI Deepfake Detector` in the main repository.

### 5. Live Cloud Compatibility Issues Resolved
1. **Headless Linux `libEGL.so.1` Missing (`src/face_extractor.py`):** ModelScope's native Streamlit builder ignores `packages.txt` and lacks OpenGL/EGL libraries, causing `mp.Image` to raise `OSError: libEGL.so.1`. Added thread-safe **OpenCV YuNet** (`cv2.FaceDetectorYN`, `face_detection_yunet_2023mar.onnx`, auto-cached outside Git) fallback on `OSError`.
2. **`transformers` 4.x vs. 5.x ViT Layer Attribute (`src/explainability.py`):** ModelScope runs `transformers >= 4.40.0` (4.x), where `ViTModel` uses `vit.encoder.layer` rather than `transformers` 5.x's `vit.layers`, causing `AttributeError` during `explain_photo`. Added `_resolve_transformer_layers` supporting `layers`, `encoder.layer`, `encoder.layers`, and `blocks`, plus tuple/`ModelOutput` hook handling.
3. **Observed Cloud Performance (`2 vCPU / 16 GB RAM`):** With models cached in RAM via `@st.cache_resource` across user sessions, a 3-model `Auto` video scan (`16` sampled frames) completed in **`99.16s`** detection + **`8.52s`** explainability visuals. On initial page open, allow **3–4 seconds** for the UI and Screen 1 video preview GIF (`4.67 MB`) to finish loading.
4. **Warmup Refresh Scan Interrupt (`apps/app.py`):** Clicking `Refresh Warmup Status` mid-scan aborted Screen 4 and restarted at `0%`. Fixed by hiding the button during `current_step == 4` and guarding `_render_screen_4_scan` with `active_scan_id`.

### 6. Clean Workspace Layout & Final Verification
- Organized repository entrypoints into [`apps/`](apps/) (`app.py`, `assets/`), deployment configs into [`deploy/`](deploy/) (`Dockerfile`, `.dockerignore`, `packages.txt`), removed the unused Gradio UI/dependency, and moved `week1_test.zip` into gitignored `data/`.
- Verified full automated suite after final workspace changes: **`54/54` tests pass** (`pytest -v tests/` across `test_app.py`, `test_detector.py`, `test_explainability.py`, `test_face_extractor.py`).

---

## 📅 Week 4 — UI Upgrade, Final Evaluation Demo Video & PR Submission
- *Planned Week 4 focus:* Upgrade and refine the Streamlit UI experience, record the final 2-minute evaluation demo video, and submit the final Pull Request (`feature/24117071-SAIVASHISTA` → `priyanshi-717:main`).
