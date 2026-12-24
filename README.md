# Deepfake Detector

## What I'm using

- **Python** 
- **OpenCV** to read images and videos and pull out frames
- **MediaPipe** to detect and crop faces (with MTCNN as a backup)
- **PyTorch + HuggingFace Transformers** to run pre-trained deepfake classifiers
- **scikit-learn** for metrics like accuracy, AUC and the confusion matrix
- **Streamlit** for the web app
- **HuggingFace Spaces** to deploy it for free
- **Google Colab** for the free GPU

## The main pipeline

This is the complete pipeline of the project.

```
Image / Video
   |
   v
1. Load & check        -> is the file valid, small enough, short enough?
   |
   v
2. Pick frames         -> image: just 1 frame | video: ~16 evenly spaced frames
   |
   v
3. Detect faces        -> MediaPipe first, MTCNN if it misses
   |
   v
4. Crop faces          -> square crop with ~25% margin, resized to 224x224
   |
   v
5. Clean up            -> skip tiny or very blurry faces
   |
   v
6. Classify            -> 2-3 pre-trained models each give a "fake" probability
   |
   v
7. Combine scores      -> image: average | video: mean of the most suspicious frames
   |
   v
8. Decide              -> Real / Fake / Uncertain + confidence
   |
   v
9. Show results        -> face boxes, heatmap of suspicious areas, score over time
```

## My 4-week plan

### Week 1: Foundations and face extraction

**Goal:** get comfortable with images, videos and faces, and build the first half of the pipeline.

- Set up Python, Colab, OpenCV, PyTorch, NumPy and MediaPipe
- Learn how images become pixels and tensors (and why OpenCV uses BGR)
- Practise resizing, cropping and colour conversion
- Read the basics of CNNs, Vision Transformers and why we use pre-trained models
- Load a video, grab a frame every second and save the frames
- Detect faces, draw boxes, crop and save them
- Handle frames with no face, and test on a few different videos

**Milestone:** video in, saved face crops out. **First PR** with code, sample outputs, README and requirements.txt.

### Week 2: Pre-trained detector (the MVP)

**Goal:** a working image deepfake detector with a simple web app.

- Pick 2-3 deepfake classifiers from HuggingFace and check which label means "fake"
- Test them on a small set of real and fake faces
- Compare full images vs cropped faces, and try different crop margins
- Combine the models by averaging their scores and choose a sensible threshold
- Build a Streamlit app: upload an image, see the faces, the score and the verdict

**Milestone:** upload a photo and get Real vs Fake with a confidence score. **Second PR.**

### Week 3: Videos, testing and making it better

**Goal:** support short videos and find out how good (and how bad) the detector really is.

- Sample frames from a video, detect the face in each and score every frame
- Try different ways of combining frame scores and keep the best one
- Test on a small benchmark subset (FaceForensics++ or Celeb-DF)
- Keep train and test videos separate so the results stay honest
- Make a confusion matrix and ROC curve, and look at where the model fails
- Improve it with a smarter ensemble or light fine-tuning
- Add heatmaps and a score-over-time plot to the app

**Milestone:** video-ready detector plus an accuracy report. **Third PR.**

### Week 4: Polish, deploy and demo

**Goal:** make it reliable, put it online and show it off.

- Clean up the code and add a few small tests
- Speed things up so it runs fine on free hosting
- Deploy to HuggingFace Spaces or Streamlit Cloud
- Write the final README with results, screenshots and limitations
- Record a 2-minute demo video
- Test with files I've never used and fix anything that breaks

---

## Week 1 Implementation

### What Was Built
- `notebooks/01_image_basics.ipynb` — Image loading with OpenCV, BGR ↔ RGB conversion, resizing, cropping, and step-by-step conversion to normalized PyTorch tensors `(1, C, H, W)`.
- `notebooks/02_video_frames.ipynb` — Video loading with `cv2.VideoCapture`, metadata inspection, and frame extraction (1 FPS, fixed interval, and evenly spaced `N` frames).
- `notebooks/03_face_pipeline.ipynb` — Face detection using MediaPipe `FaceDetector` (Tasks API), bounding-box visualization, `+25%` margin square cropping (`224x224`), and no-face / invalid-crop handling.
- `src/frames.py` & `src/face_detect.py` — Reusable Python modules for frame extraction, face detection, and safe cropping.
- `run.py` — Command-line pipeline (`Video → Frame Extraction → Face Detection → Face Cropping → Saved Faces`).

### Libraries Used
- `opencv-python` — Image/video I/O, color conversion, resizing, and cropping
- `mediapipe` — `FaceDetector` (Tasks API with `blaze_face_short_range.tflite`)
- `torch` & `numpy` — Tensor representation and array operations
- `matplotlib` & `pillow` — Visualization and image handling
- `notebook` — Interactive Jupyter notebooks

### Setup & Installation
```bash
python -m pip install -r requirements.txt
```

### How to Run
**1. Run the CLI pipeline on a video:**
```bash
python run.py --video path/to/video.mp4 --mode even --num-frames 16
```
Optional flags:
- `--mode 1fps|fixed|even` (frame sampling strategy)
- `--step 12` (frame interval when `--mode fixed`)
- `--largest-only` (save only the largest face per frame)

**2. Run the Jupyter notebooks:**
```bash
python -m notebook
```
Open `notebooks/01_image_basics.ipynb`, `notebooks/02_video_frames.ipynb`, and `notebooks/03_face_pipeline.ipynb`.

### Sample Output
![Face Detection Demo](outputs/screenshots/face_detection_demo.png)

