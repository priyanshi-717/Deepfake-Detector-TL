# Deepfake Detector

## 1. Project Overview

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

**Original project attribution:** Built on top of [`priyanshi-717/Deepfake-Detector-TL`](https://github.com/priyanshi-717/Deepfake-Detector-TL).

> **Note:** Deepfake classification and model training have **not** been implemented yet. At this stage (Week 1), the project prepares cropped face images from video inputs; predicting whether a face is real or manipulated will be added in future stages.

### Pre-requisites & What You'll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You'll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.

---

## 2. Week 1 Objectives

This repository currently implements the **Week 1** modular video face-extraction pipeline:

1. Extract frames from an input video at a fixed rate (1 frame per second by default).
2. Detect faces in each extracted frame using MediaPipe Tasks `FaceDetector` with the pretrained BlazeFace short-range model.
3. Save annotated frames (with green bounding boxes drawn on copies) for visual inspection while keeping the original extracted frames unmodified.
4. Crop individual face regions from the **original** unannotated frames using shared boundary clamping for downstream model input.
5. Provide an `argparse`-based CLI with per-video output isolation and safe cleanup of pipeline-owned files across repeated runs.

---

## 3. Technologies Used

- **Python (`3.13`)**: Core programming language used across all modules and test scripts.
- **OpenCV (`opencv-python==5.1.0.95`)**: Reads video streams, extracts frames, handles BGR/RGB color conversion, draws bounding boxes, and writes JPG outputs.
- **NumPy (`numpy==2.5.5`)**: Represents images as arrays and performs boundary-clamped array slicing for face cropping.
- **MediaPipe (`mediapipe==1.4.0`)**: Provides the MediaPipe Tasks `FaceDetector` API (`vision.FaceDetector`) for synchronous face detection.
- **BlazeFace (`blaze_face_short_range.tflite`)**: Lightweight pretrained TensorFlow Lite face detection model run through MediaPipe Tasks.
- **PyTorch (`torch==2.15.0`)**: Installed for upcoming deep learning model training and inference stages.
- **TorchVision (`torchvision==0.29.2`)**: Installed for upcoming image preprocessing transforms and pretrained vision backbones.

---

## 4. Project Structure

```text
Deepfake-Detector-TL/
│
├── data/
│   ├── input/
│   │   ├── .gitkeep                  # Place local input videos here (videos are gitignored)
│   │   └── example_video.mp4         # Local Week 1 demonstration input (gitignored)
│   │
│   └── output/
│       ├── .gitkeep
│       ├── example_output/           # Included complete demonstration results (91 / 91 / 66 files)
│       │   ├── 01_frames/
│       │   ├── 02_detected_faces/
│       │   └── 03_cropped_faces/
│       └── runs/                     # Default runtime outputs for arbitrary videos (gitignored)
│           └── <video_stem>/
│               ├── 01_frames/
│               ├── 02_detected_faces/
│               └── 03_cropped_faces/
│
├── models/
│   └── .gitkeep                      # Place blaze_face_short_range.tflite here (gitignored)
│
├── notebooks/
│
├── src/
│   ├── __init__.py
│   ├── video_processor.py
│   ├── face_detector.py
│   ├── face_cropper.py
│   └── pipeline.py
│
├── tests/
│   ├── test_video_processor.py
│   ├── test_face_detector.py
│   ├── test_face_cropper.py
│   └── test_pipeline.py
│
├── .gitignore
├── Contributing.md
├── requirements.txt
└── README.md
```

---

## 5. Module Descriptions

### `src/video_processor.py`
Implements `OWNED_FRAME_PATTERN`, `remove_matching_files(directory, pattern)`, and `extract_frames(video_path, output_dir, frames_per_second=1.0)`.
- Validates that `frames_per_second > 0`, the video exists, `cv2.VideoCapture` opens it cleanly, and the reported FPS is positive.
- Removes only previous pipeline-owned `frame_#####.jpg` files in `output_dir` *after* the video is confirmed readable, preserving unrelated files.
- Saves frames at the computed sampling interval (`frame_00000.jpg`, `frame_00001.jpg`, ...), raises `OSError` if a write fails, releases `VideoCapture` in a `finally` block, and returns metadata including `saved_frame_paths`.

### `src/face_detector.py`
Implements `detect_faces(image, model_path=None, min_detection_confidence=0.3)`.
- Uses the MediaPipe Tasks `FaceDetector` API with `blaze_face_short_range.tflite` (loaded once, cached across calls, and closed on config change or process exit).
- Validates the input BGR `uint8` image and confidence range `[0.0, 1.0]`, checks that the model file exists, converts BGR to RGB, and wraps it as `mp.Image(image_format=mp.ImageFormat.SRGB, ...)`.
- Returns a list of bounding-box dictionaries containing integer `x`, `y`, `width`, and `height` pixel coordinates (or `[]` when no faces are detected).

### `src/face_cropper.py`
Implements `clamp_face_box(image_shape, face)` and `crop_faces(image, faces, output_dir, prefix="face")`.
- `clamp_face_box()` is shared by both annotation drawing and cropping so bounding boxes and crops always match.
- Clamps boxes to image bounds, skips malformed, non-positive, or out-of-frame boxes, creates `output_dir` if needed, raises `OSError` if a JPG write fails, and returns a list of saved `Path` objects.

### `src/pipeline.py`
Implements `OWNED_CROP_PATTERN`, `video_output_directories(video_path, output_dir=None)`, `process_video(video_path, frames_dir, detected_faces_dir, cropped_faces_dir)`, `build_parser()`, and `main(argv=None)`.
- **Complete pipeline flow:**
  1. Uses `output_dir` directly when `--output` is supplied (no extra video-name folder is nested inside it), or defaults to `data/output/runs/<video_stem>/` with subfolders `01_frames/`, `02_detected_faces/`, and `03_cropped_faces/`.
  2. Calls `extract_frames()` to validate the video and extract raw frames into `01_frames/`.
  3. Clears only pipeline-owned files (`frame_#####.jpg` in `02_detected_faces/` and `frame_#####_face_###.jpg` in `03_cropped_faces/`), leaving unrelated files intact.
  4. Loads each frame written by Stage 1, calls `detect_faces()`, draws green bounding boxes on a **copy** using `clamp_face_box()`, and saves the annotated frame to `02_detected_faces/`.
  5. Passes the **original** unannotated frame to `crop_faces()` with prefix `<frame_stem>_face` to save individual crops into `03_cropped_faces/`.
  6. Returns summary statistics (`total_frames_extracted`, `total_frames_processed`, `total_faces_detected`, `total_cropped_faces_saved`).

---

## 6. Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/NIh-A-r/Deepfake-Detector-TL.git
   cd Deepfake-Detector-TL
   ```

2. **Create and activate a virtual environment (Python 3.13):**

   On Windows (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   On macOS / Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

---

## 7. BlazeFace Model Setup

Face detection uses Google's pretrained **BlazeFace** short-range model (`blaze_face_short_range.tflite`) via the MediaPipe Tasks API. The model binary is not committed to the repository and is not downloaded automatically at runtime.

Download the official model file and place it inside `models/`:

```text
models/blaze_face_short_range.tflite
```

Official MediaPipe model URL:
- `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite`

Example using `curl`:

```bash
curl -L -o models/blaze_face_short_range.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/latest/blaze_face_short_range.tflite
```

---

## 8. Providing Input Videos & Running the Pipeline

You can pass **any** local video path via `--input` (local input videos are ignored by `.gitignore` and excluded from Git). The original demonstration input video (`data/input/example_video.mp4`) is excluded from the repository, while its complete processed output is included under `data/output/example_output/` so reviewers can inspect the actual results directly. You can supply your own video using `--input`.

With your virtual environment activated, run the CLI from the repository root:

```bash
# Default output -> data/output/runs/example_video/
python -m src.pipeline --input "data/input/example_video.mp4"
```

Run on an arbitrary video path:

```bash
# Default output -> data/output/runs/test/
python -m src.pipeline --input "C:/Videos/test.mp4"
```

Specify an explicit custom output directory with `--output` (used directly, without nesting another video-name folder inside it):

```bash
# Explicit output -> data/output/runs/my_test/
python -m src.pipeline --input "C:/Videos/test.mp4" --output "data/output/runs/my_test"
```

### Output Structure & Persistence

Every run creates the same three subdirectories inside its target folder:

```text
data/output/runs/<video_stem>/    # (or the exact folder passed to --output)
    01_frames/                    # Original extracted frames (frame_00000.jpg, ...)
    02_detected_faces/            # Annotated copies with bounding boxes
    03_cropped_faces/             # Cropped faces from original frames (frame_00008_face_000.jpg, ...)
```

- **Separate outputs per video:** Default runs write to `data/output/runs/<video_stem>/`, so processing another video will not overwrite `data/output/example_output/` or another video's output folder.
- **Persistent results:** All extracted frames, annotated frames, and cropped faces are saved directly to disk and remain available after closing VS Code or your terminal.
- **Safe reprocessing:** Re-running the same video into the same output folder cleans only pipeline-owned files (`frame_#####.jpg` and `frame_#####_face_###.jpg`) and preserves unrelated files and folders.

### Running the Lightweight Test Scripts

Each script can be executed independently from the repository root:

```bash
python tests/test_video_processor.py
python tests/test_face_detector.py
python tests/test_face_cropper.py
python tests/test_pipeline.py
```

---

## 9. Sample Execution Results

Reproduced on `data/input/example_video.mp4` (previously `walking.mp4`) using Python 3.13.15:

- **Input video:** `data/input/example_video.mp4` (12.0 FPS, 1091 total frames, 90.92 seconds)
- **Preserved example output:** `data/output/example_output/`
- **Default CLI output directory:** `data/output/runs/example_video/`
- **Total frames extracted:** 91
- **Total frames processed:** 91
- **Total faces detected:** 66
- **Total cropped faces saved:** 66

Note: Only `example_video.mp4` was available as a real input video. Default/custom output routing, repeated-run cleanup, and cross-video isolation were verified using synthetic videos in temporary directories via `tests/test_pipeline.py`.

---

## 10. Representative Screenshots

Sample outputs from `data/input/example_video.mp4` (extracted frame 40, where 2 faces were detected):

| Original Extracted Frame | Annotated Frame (Bounding Boxes) |
| --- | --- |
| ![Original frame 40](data/output/example_output/01_frames/frame_00040.jpg) | ![Detected faces frame 40](data/output/example_output/02_detected_faces/frame_00040.jpg) |

Cropped face regions extracted from the original unannotated frame 40:

| Face 0 (`frame_00040_face_000.jpg`) | Face 1 (`frame_00040_face_001.jpg`) |
| --- | --- |
| ![Cropped face 0](data/output/example_output/03_cropped_faces/frame_00040_face_000.jpg) | ![Cropped face 1](data/output/example_output/03_cropped_faces/frame_00040_face_001.jpg) |

*(The complete example output — 91 original frames, 91 annotated frames, and 66 cropped faces — is included in the repository under `data/output/example_output/`. The original input video is excluded; supply your own video with `--input` to generate new runs under `data/output/runs/`.)*

---

## 11. Limitations

- **No deepfake classification yet:** Deepfake classification and model training have not yet been implemented. The current pipeline only extracts frames, detects faces, and saves crops.
- **Detection sensitivity:** BlazeFace short-range may miss faces depending on face size, head pose/angle, motion blur, lighting, or occlusion.
- **Confidence threshold:** `src/face_detector.py` defaults to `min_detection_confidence=0.3`, trading higher recall against potential false positives.
- **Filename-stem output collision (default mode):** When `--output` is omitted, output directories are keyed by the video's filename stem (`data/output/runs/<stem>/`). Two different input videos with the same filename stem (e.g., `folder_a/clip.mp4` and `folder_b/clip.mp4`) will map to the same folder unless you pass distinct `--output` directories.

---

## 12. 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)** *(Current)*
  - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
  - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
  - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
  - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
  - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
  - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
  - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
  - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
  - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
  - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
  - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

## 13. Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

## 14. Deliverables

- [x] Week 1 modular video frame extraction, face detection, and face cropping pipeline
- [ ] End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ] Deployed Streamlit / HuggingFace Spaces web app
- [ ] GitHub repo with accuracy notes + 2-minute demo video
