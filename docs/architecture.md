# Pipeline Architecture

This document outlines how media flows through the analyzer from raw pixels to per-face and video-level verdicts.

## End-to-End Flow

```
Input Image / Video
        |
        v
[Video Sampling] (video_utils.py)
  - Uniformly sample N frames across the clip duration
        |
        v
[Face Detection & Padded Cropping] (face_detector.py)
  - Primary: MediaPipe face detector (when available)
  - Fallback: OpenCV Haar cascade frontal face detector
  - Adds configurable bounding-box margin (default 35%) so jawline,
    hairline, and immediate background blending boundaries stay inside the crop
  - Optional full-frame fallback when no face is found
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
          - Image: per-face scores + side-by-side model agreement
          - Video: frame timeline + top-K suspicious average / mean / max
```

## Why Padded Face Crops Matter

Face-swap and generative models typically introduce subtle artifacts along the chin, cheek, hairline, and immediate background transitions. Tightly cropped faces often discard those cues (and crop too closely for `CommunityForensics-DeepfakeDet-ViT` and `SigLIP2` context). Adding a 35% margin preserves blending seams and surrounding context while keeping the face centered.

## Why Compare CommunityForensics ViT and SigLIP2

Single pre-trained classifiers can overfit to the generator families present in their training data. Comparing two distinct vision backbones side by side—a lightweight ViT-Small trained across 4,803 generators (`buildborderless/CommunityForensics-DeepfakeDet-ViT`) and a SigLIP2 vision encoder (`prithivMLmods/deepfake-detector-model-v1`)—makes model disagreement explicit instead of hiding behind one score.

## Video Aggregation Modes

- **Top-K Mean (default, K=5 or 30% of detected frames):** Deepfake videos frequently contain frames with momentary occlusion, profile poses, or unedited transitions. Averaging the highest-scoring faces reduces dilution from neutral frames while avoiding single-frame outliers from pure `max`.
- **Mean:** Averages fake probability across all sampled frames with a detected face.
- **Max:** Flags a clip using its single most suspicious frame (high sensitivity, higher false-positive risk).
