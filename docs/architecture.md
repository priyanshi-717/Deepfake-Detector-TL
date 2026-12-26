# Pipeline Architecture

This note explains how images and videos move through the analyzer from input pixels to face crops, per-model probabilities, and video summaries.

## End-to-End Flow

```
Input Image / Video
        |
        v
[Video Sampling] (video_utils.py)
  - Single VideoCapture open per clip
  - Uniformly sample N frames across the clip (up to max_duration_seconds)
        |
        v
[Face Detection & Padded Cropping] (face_detector.py)
  - Primary: MediaPipe BlazeFace detector (when available)
  - Fallback: OpenCV Haar cascade frontal face detector
  - Adds bounding-box margin (default 35%) to keep jawline, hairline,
    and blending edges inside the crop
  - Optional full-frame fallback when no face bounding box is detected
        |
        +------------------------------+
        |                              |
        v                              v
[Neural Classifiers]             [Signal Forensics]
(detector.py)                    (forensics.py)
- CommunityForensics ViT-Small   - 2D FFT radial high-frequency ratio
- SigLIP2 Deepfake Detector v1   - Inner vs. border Laplacian variance
- Optional ViT baselines         - High-pass RGB residual noise std
        |                              |
        +--------------+---------------+
                       |
                       v
        [Temporal & Multi-Model Aggregation] (pipeline.py)
          - Image: per-face scores + model breakdown from worst face
          - Video: frame timeline, top_k_mean / mean / max, temporal consistency
```

## Padded Face Crops

Face-swap and generative models often leave blending seams or texture discontinuities around the chin, cheeks, ears, and hairline. Tight bounding boxes trim those edges away. Adding a `0.35` margin keeps surrounding context inside the crop while centering the face.

## Running Two Backbones Side by Side

A single pretrained classifier can miss generator families outside its training set. Running `buildborderless/CommunityForensics-DeepfakeDet-ViT` (ViT-Small trained across 4,803 generators) alongside `prithivMLmods/deepfake-detector-model-v1` (SigLIP2 encoder) shows both probabilities together and flags cases where the two models disagree by `>= 0.30`. Optional `model_weights` can also weight models during ensembling.

## Video Aggregation Modes

Given `n` scored frames sorted from highest to lowest fake probability:

- **Top-K Mean (default):** Averages the top `k = max(1, ceil(0.30 * n))` frame scores. This keeps short unedited segments or profile frames from diluting manipulated segments while reducing single-frame noise spikes compared to `max`.
- **Mean:** Averages fake probability across all scored frames.
- **Max:** Uses the single highest-scoring frame in the clip.

## Temporal Consistency and Coverage Metrics

`VideoAnalysisResult` also records frame coverage and stability signals:

- `faces_detected_frame_count`: number of sampled frames where the face detector actually found a bounding box (excluding full-frame fallbacks).
- `duration_truncated`: `True` when a clip exceeds `max_duration_seconds` (60s by default) and sampling stopped early.
- `score_std`: population standard deviation of per-frame fake probabilities across scored frames.
- `max_frame_delta`: largest absolute probability jump between two consecutive scored frames.
- `box_jitter`: mean Euclidean step distance between normalized face box centers `(cx / width, cy / height)` across consecutive frames with real face detections.
