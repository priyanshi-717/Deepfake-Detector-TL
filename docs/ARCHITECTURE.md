# Architecture

## Implemented in Phase 0

The project has one importable source package, a CPU-only development environment, and tests for import resolution, NumPy operations, and OpenCV image processing on a synthetic array. Tests run independently of models, media files, and hosting.

## Implemented in Phase 1.1

`src.preprocessing.image_processor` loads JPEG and PNG images from filesystem paths or encoded bytes and returns `uint8` HWC arrays with three RGB channels. Both entry points share the same signature checks, OpenCV decode path, decoded-array validation, and channel conversion. Encoded inputs are limited to 10 MiB; decoded arrays are limited to 12,000 pixels per side and 40 million pixels total. These decoded limits are checked after OpenCV decoding, so they are not a decompression-bomb defense. Grayscale is replicated into RGB; alpha is discarded without compositing. See the [Phase 1 record](phases/PHASE_01.md) for exact contracts and limitations.

## Implemented in Phase 1.2

`src.preprocessing.video_processor.sample_video_frames(path, num_frames=16)` returns a `VideoSample` containing ordered `SampledFrame` records and `VideoMetadata`. Each frame is RGB `uint8` HWC plus its original index and a constant-FPS-derived timestamp. Metadata names backend-reported properties explicitly; estimated duration is reported frame count / FPS. Sampling uses rounded uniform indices over the inclusive first-to-last range, with the floor midpoint for a one-frame request. Sequential decoding stops at the last target, retains only sampled images, and refuses targets requiring over 3,600 reads. See the [Phase 1 record](phases/PHASE_01.md) for limits, codec policy, assumptions and decoder safety limitations.

## Implemented in Phase 2

`FaceDetector.detect` runs YuNet on CPU and maps boxes to original RGB coordinates. `crop_faces` copies clipped crops, and `extract_frame_faces` preserves sampled frame indices and estimated timestamps. The CLI uses the Phase 1 loaders and writes PNG crops under a save limit. See the [Phase 2 record](phases/PHASE_02.md).

## Implemented in Phase 4

`src.classifier.FaceClassifier(artifact_dir=...)` loads the approved [Phase 3 ViT](phases/PHASE_03.md) once per instance on CPU in FP32. By default it reads the existing local cache at `.development/batch_3_3/artifacts/`. The directory must contain the three manifest-pinned files. Initialization verifies each size and digest before consuming the verified bytes.

`classifier.classify(crop)` accepts one HWC RGB `uint8` NumPy array, typically `FaceCrop.image`, under the existing 12,000-pixel side and 40 MP limits. It returns a frozen `ClassificationResult` with `real_score` and `fake_score` softmax scores. Calibration has not been established. The shipped transform uses bilinear resize to 224×224, rescaling by 1/255 and per-channel mean and standard deviation of 0.5. Training normalization remains unresolved.

Invalid crops raise `TypeError` or `ValueError`. Artifact, initialization, and inference failures raise `ArtifactError`, `ModelLoadError`, and `InferenceError` respectively. Install the existing optional ML stack to initialize the classifier.

The public API passed bounded real-checkpoint integration using a synthetic
RGB crop and a verified YuNet crop. See [Phase 4](phases/PHASE_04.md) for
measurements and review status.

## Planned application

1. **Media input** validates and decodes an image or short video. Video processing samples frames with a bounded policy.
2. **Face extraction** detects faces and provides crops. Unreadable media, absent faces, and multiple faces need explicit handling.
3. **Inference** applies the selected checkpoint's input transform and returns a manipulation score. Document score meaning and threshold selection during model evaluation.
4. **Aggregation** applies a documented rule to face or frame scores and reports the amount of evidence available for a video.
5. **Streamlit** manages uploads and presents image or video results. Benchmark evaluation should call the same processing and inference code independently of the web interface.

Keep the components in one local application. A service split would add overhead without a demonstrated need.
