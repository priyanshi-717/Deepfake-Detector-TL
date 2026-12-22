# Phase 6 — Video detection and temporal score aggregation

## Batch 6.1 API

`VideoDetectionPipeline(detector, classifier).process(path, num_frames=16)`
returns a `VideoDetectionResult`. Supply dependencies that implement
`detect(RGBImage)` and `classify(RGBImage)`, such as `FaceDetector` (YuNet)
and `FaceClassifier` (local CPU ViT). Construct them once to reuse them
across calls. Serialize calls that share a YuNet detector because it mutates
the OpenCV backend's input size.

With the existing CPU dependencies and pinned local artifacts provisioned,
run from the repository root. See the [local artifact setup](../LOCAL_IMAGE_APP.md).

```python
from src.classifier import FaceClassifier
from src.preprocessing import FaceDetector
from src.video_pipeline import VideoDetectionPipeline

pipeline = VideoDetectionPipeline(FaceDetector(), FaceClassifier())
result = pipeline.process("clip.avi", num_frames=8)
summary = result.summary
print(f"Detection coverage: {summary.detection_coverage:.1%}")
if summary.scores is None:
    print("No prediction")
else:
    print(summary.scores, summary.peak)
```

`result.metadata` contains the reported video properties.
`result.frames` contains the sampled frame records, including no-face frames.

- The sampler accepts local MP4 and AVI paths. The existing limits are
  50 MiB, 60 seconds of reported duration, 1,920 pixels on the longest side,
  2,073,600 pixels per decoded frame, 3,600 sequential reads and 32 sampled
  frames. Requests default to 16 samples and allow 1–32. The sampler chooses
  uniformly spaced indices over the reported frame range, using the midpoint
  for a one-frame request. The [Phase 1 record](PHASE_01.md) describes container checks,
  constant-FPS timestamp estimates, and decoding limits.
- Each frame record preserves its original zero-based index and estimated
  timestamp in seconds. It includes every retained face in detector order,
  with its detection coordinates and confidence, clipped crop coordinates
  and named Real/Fake scores. Boxes use original-frame coordinates with
  exclusive right and bottom edges. The existing 15% crop margin applies.
- The pipeline allows ten detections per sampled frame, matching YuNet's
  default cap. A detector that returns more triggers `FaceDetectionError`
  for that frame before cropping or classification. At most 320
  classifier calls are possible per video (32 × 10), or 160 with the default
  16-frame sample. Classifier calls run sequentially. The bounded sample and
  current frame's crops are temporary. The result holds metadata and scores.
- An invalid crop aborts with `FaceDetectionError`. Each classifier result
  must contain finite Real/Fake scores in [0, 1] that sum to one within
  `1e-6`. Invalid scores raise `InferenceError`, including for faces that
  would lose the frame maximum. Decode and dependency exceptions propagate.
  A failure at any point aborts the call without a partial result.

## Temporal aggregation

1. For each sampled frame, select the face with the highest Fake score.
   A tie keeps the first face in detector order. The frame's Real and Fake
   scores both come from that face.
2. Average the selected Real scores and the selected Fake scores separately.
   Each classified frame has equal weight. A frame with no face has
   `scores=None` and contributes to neither mean.
3. Report the numbers of sampled frames, classified frames, no-face frames
   and classified faces. Detection coverage is classified frames divided by
   sampled frames. The peak records the highest Fake score and the frame
   index and timestamp. If several frames share that peak, use the lowest
   original frame index.
4. A video with zero classified frames has zero coverage and
   `summary.scores=None` and `summary.peak=None`. This signals no prediction.

For example, if three sampled frames yield pairs (Real 0.625, Fake 0.375),
no face, and (Real 0.125, Fake 0.875), the summary is Real 0.375 and Fake
0.625 with coverage of 2/3. The third sampled frame supplies the peak.

The maximum can favor an isolated high-scoring face, especially in crowded
frames. Detections may correspond to different people over time. Sampling can
miss short events, and missed detections can bias the means. The scores
summarize classified samples and lack probability calibration. Batch 6.1
adds no video decision threshold or identity tracking. The decoder's native
allocation and hang limitations still apply.

## Batch 6.1 independent acceptance

Batch 6.1 received formal independent acceptance with zero blocking findings.
The reviewer verified all 46 archive entries, parsed 26 Python files and ran
seven scenario groups using the pipeline, sampling logic, aggregation and
NumPy cropper with substituted OpenCV capture and model dependencies. The
archived local regression reported 181 passes. The reviewer did not reproduce
a fresh full independent regression.

## Batch 6.2 controlled local validation

One YuNet instance and one pinned CPU ViT instance processed four temporary
MJPEG AVI clips at 5 FPS through the public video API. Fixtures used the
verified NASA astronaut portrait, a dimmed copy, and synthetic black frames.
The clips yielded six classifier calls against a hard ten-call test budget.
An independent calculation verified the means, coverage and peak from the
serialized per-face scores, including omission of no-face samples.

| Clip | Sampled indices | Faces by sample | Coverage | Mean Real / Fake | Peak Fake (index, seconds) |
| --- | --- | --- | ---: | --- | --- |
| Portrait | 0, 2 | 1, 1 | 100% | 0.931894 / 0.068106 | 0.072409 (2, 0.4) |
| Mixed | 0, 2, 4 | 1, 0, 1 | 2/3 | 0.931400 / 0.068600 | 0.073396 (4, 0.8) |
| Blank | 0, 1 | 0, 0 | 0% | No prediction | Absent |
| Two portraits | 0 | 2 | 100% | 0.947923 / 0.052077 | 0.052077 (0, 0.0) |

The decoded dimensions were 512 × 512 for the first three clips and
1,024 × 512 for the two-portrait clip. JPEG compression changed portrait
pixels, and some detected crop coordinates differed from the still-image
case. The run therefore used only scores from the decoded video frames.

YuNet and ViT initialized in 6.537 ms and 5.943 s, respectively. The decoder
took 12.487–15.587 ms per clip. Instrumented pipeline calls took
61.846–667.964 ms. The six classifier calls took 268.877–296.880 ms
(median 277.603 ms). The worker exited normally after 11.312 s with
1,013,981,184 bytes peak working set and 1,125,425,152 bytes peak commit.
Minimum sampled available host RAM was 3,660,734,464 bytes. The first
attempt stopped before model initialization because available RAM fell
below 4 GiB at the last preflight check. The retry used the same safeguards.

Batch 6.2 received formal independent acceptance with zero blocking findings
within the controlled local CPU video inference scope. The reviewer verified
all 55 archive entries, parsed 30 Python files and compared all 41 public
snapshots against Batch 6.1. Only this Phase 6 record had changed. The reviewer
ran the evidence checker, recomputed all four summaries, coverage values,
peak scores, face counts and classification measurements, reviewed the
Windows supervisor and both attempts, and verified the archived 181 passing
tests. Fresh Windows inference and a complete independent regression were
not reproduced.

## Limits and closure status

The validation covered generated clips containing genuine portraits and blank
frames. No genuinely deepfake video was evaluated. The maximum 320-call
workload remains unbenchmarked. The measurements describe this controlled
run and establish neither benchmark accuracy nor calibration.

Aggregation uses a fixed rule over sampled face scores. The API has no
temporal model, identity tracking, or calibrated video-level probability.
Training normalization, benchmark accuracy, mentor model approval and
public deployment licensing remain unresolved. Video Streamlit integration
is deferred to the dashboard milestone.

## Final independent acceptance

Batch 6.3 and Phase 6 received final independent acceptance with zero blocking
findings within the controlled local CPU video inference scope. The reviewer
verified all 61 archive entries, confirmed that 38 protected public snapshots
and 14 Batch 6.2 evidence files were unchanged, parsed 30 Python files, and
verified all four aggregation cases using the included evidence checker.

Revision PDF 08 was prepared externally. Personal study remains pending.
The manual local Phase 6 commit is pending. Phase 7 requires separate
authorization.
