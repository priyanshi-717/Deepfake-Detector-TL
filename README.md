# Deepfake Detector: Image & Video Analyzer

**Chakshu (25114021)** · Approach

> A system that doesn't just say "fake" but shows *how sure it is*, *where in the video* it suspects manipulation, and *which part of the face* drove that decision, built on a model trained and tested under a strict protocol.

## The problem

AI-generated faces and manipulated videos are now easy to produce, and most simple detectors give a single score with no explanation. Detectors are also known to break on fakes from a generator they weren't trained on. This project treats detection as an engineering and evaluation problem, not just a model call.

## The core idea

Build detection as a chain of small, swappable stages. Measure off-the-shelf detectors first, then train a model of my own under one fixed preprocessing recipe and a leakage-free split, and compare the two honestly.

```
 image / short video
        |
        v
 [ Sample frames ]  ->  [ Detect faces ]  ->  [ One fixed crop recipe ]
                                                   |
                                  +----------------+----------------+
                                  v                                 v
                     [ Pre-trained baseline ]            [ My fine-tuned model ]
                                  |                                 |
                                  +----------------+----------------+
                                                   v
                              [ Aggregate scores over time ]
                                                   |
                                                   v
                     verdict + confidence + timeline + Grad-CAM heatmap
```

## Stage by stage

| Stage | What happens | Tool | Why this choice |
|---|---|---|---|
| Frame sampling | Evenly spaced frames across the clip | OpenCV | Covers the whole video cheaply, so CPU hosting stays possible |
| Face detection | Find every face | MediaPipe Tasks API (BlazeFace) | Fast and supported; the old `mp.solutions` API is removed in current releases |
| Crop | Square crop with the face at a fixed fraction of the frame | Custom `matched_crop` | Training and inference use the same crop, because scores shifted strongly with framing |
| Classification | Real vs AI-manipulated | EfficientNet-B0 fine-tuned on FaceForensics++, plus a pre-trained baseline | A model trained on one recipe, compared against off-the-shelf detectors |
| Aggregation | Combine per-frame scores into one video score | Mean, median, top-k mean | One bad frame shouldn't decide the verdict; the three are compared |
| Explanation | Heatmap over the face crop | Grad-CAM | Shows what the model relied on |
| Interface | Upload, results, charts | Streamlit, deployed on HuggingFace Spaces | Free, shareable demo |

## What makes this different from a basic wrapper

- **Pre-trained detectors were tested before being trusted.** Three HuggingFace detectors reproduce 94 to 99.5% on the data they were trained on, but fall to roughly chance on my own images once every image gets the same framing, and on Celeb-DF. That is why the project trains its own model.
- **One crop recipe everywhere.** In the training data of the best baseline the face fills about 41% of the image height. My default padded crop showed it at about 67%, and scores shifted toward "fake". Training and inference now share one crop.
- **Leakage-free splits.** Training uses the official FaceForensics++ video-level split (720/140/140 videos), so no person or video appears in two splits, and a check enforces it.
- **Datasets are audited for shortcuts.** Before use, each dataset gets a check of whether a trivial feature (image size, file size, brightness, sharpness) separates the classes. Two candidate datasets were rejected on this check.
- **Augmentation against shortcuts.** Random face scale, JPEG compression, blur and downscaling, so the model can't lean on framing or resolution.
- **Disagreement is a feature.** If the baseline and my model disagree, the app says so.
- **Failures are reported,** not hidden.

## Data

- **Train / validation / test:** FaceForensics++ (C23), five manipulation methods plus original videos, official split. Faces are extracted by my own pipeline, balanced between real and fake frames.
- **Cross-dataset test:** Celeb-DF v2, never used for training.
- **Extra checks:** my own 45 real, GAN and diffusion faces.
- Datasets are not committed to the repo.

## How I'll measure success

- Frame-level and video-level AUC, accuracy, precision, recall and a confusion matrix on the FF++ test split
- The same metrics on Celeb-DF to measure the generalization gap
- My model against the pre-trained baselines on identical crops
- Comparison of aggregation methods
- Failure analysis (pose, lighting, compression, manipulation method)

## What the user will see

Upload an image or a short video, and get bounding boxes on each face, a Real/Fake score, the video timeline, the most suspicious frames, and a heatmap over the face.
