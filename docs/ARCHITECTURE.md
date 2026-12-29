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

## Implemented in Batch 5.1

`src.image_pipeline.ImageDetectionPipeline(detector, classifier)` accepts
reusable dependencies implementing `detect(image)` and `classify(crop)`.
The production adapters are `FaceDetector` and `FaceClassifier`. Construct
them once at the application boundary so setup failures surface there.
Serialize calls that share a YuNet instance because detection mutates its
input size.

`process(source)` accepts a JPEG/PNG path or encoded bytes, using the existing
decoder and input limits. It returns the original decoded RGB array and a
tuple of scored faces in detector order. Each entry retains the detection
box and score, the clipped crop box, a copied RGB crop, and the classifier's
named Real/Fake scores. Both boxes use original-image coordinates with
exclusive right and bottom edges. Detector filtering and its configured
face cap still apply.

Zero detections return an empty tuple and skip inference. Any malformed
or fully out-of-image detection aborts with `FaceDetectionError`. Input
and dependency failures propagate with their original types. If any crop
or classification fails, the call returns no result. Scores are per face.
The pipeline applies no classification threshold or image-level aggregation.

## Implemented in Batch 5.2

`app.py` provides an explicit analysis action for one JPEG or PNG through
the accepted image pipeline. The upload is constrained to 4 MiB and its
format and dimensions are checked before OpenCV decodes it. The UI
shows the original RGB image, each retained face crop and its named
model scores. The higher score determines the displayed model prediction,
with an explicit tie and a separate no-face result.

Streamlit caches the detector, classifier and pipeline lock together.
The lock serializes entire analyses that share the mutable detector.
The cache contains no uploads or results. Each session holds only its
current result and the upload identity needed to invalidate stale state.
See [local setup, resource limits and verification](LOCAL_IMAGE_APP.md).

The production app passed the [controlled local CPU evaluation](phases/PHASE_05.md)
with the pinned YuNet and ViT artifacts.

## Implemented in Batch 6.1

`src.video_pipeline.VideoDetectionPipeline(detector, classifier)` uses the same
injected model contracts as the image pipeline. It takes a local MP4 or AVI
path and delegates decoding, limits and uniform sampling to the Phase 1
sampler. Each sampled RGB frame goes through detection, clipped cropping
and sequential inference. The video pipeline enforces ten faces per frame
for a maximum of 320 classifier calls at the 32-frame sample limit.

The result holds video metadata, a record for each sampled frame, and a
summary. Face records hold both boxes and named scores. The sampler's RGB
frames and the current frame's copied crops are temporary processing data.
The result contains no pixel arrays. Decode, detection, crop and inference
failures abort the call.

`src.video_aggregation` selects the highest-Fake face per frame and averages
the paired Real/Fake scores across classified frames. It reports counts,
detection coverage and the peak Fake score with its frame index and timestamp.
Zero classified frames yield absent summary scores and peak. See the
[Phase 6 API example, policy, limits and accepted CPU run](phases/PHASE_06.md).

## Implemented in Batch 7.2

The benchmark CLI validates a dataset-relative JSON manifest, initializes
one pinned YuNet detector and ViT classifier, then runs
`src.benchmark_evaluation.evaluate` with the Phase 6 backend. The runner
accepts an injected processor for controlled tests. It applies a fixed
threshold to the aggregate Fake score and retains every sample outcome,
including no-face results and recoverable failures. The JSON report includes
manifest provenance, per-video results, timing and metrics with explicit
denominators. See the [Phase 7 evaluator contract](phases/PHASE_07.md).

## Planned application work

Video Streamlit integration remains deferred to the dashboard milestone.

Keep the components in one local application. A service split would add overhead without a demonstrated need.
