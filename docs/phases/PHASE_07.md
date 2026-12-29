# Phase 7 | Video benchmark evaluation

## Batch 7.2 evaluator

The evaluator reuses the [Phase 6 video pipeline](PHASE_06.md) with one
detector and one classifier per run. It processes manifest entries
serially in their listed order and requests eight frames by default. The
existing sampler, YuNet settings, pinned classifier preprocessing and video
aggregation apply. Each classified frame contributes the Real/Fake pair
from its highest-Fake face, and the pipeline averages those pairs across
classified frames. The evaluator preserves the original aggregate scores
and predicts Fake at an aggregate Fake score of 0.50 or higher. Any lower
score predicts Real. This policy is fixed before evaluation.

## Manifest and local CLI

Store the dataset, manifest and results outside tracked files, for example
under the ignored `.development/benchmark/` directory. The manifest is a
nonempty UTF-8 JSON array. Each entry requires a unique, case-sensitive
`sample_id`, a portable relative `video_path`, a case-sensitive `label`
(`Real` or `Fake`), a `dataset` and a `split`. Optional `source_group` and
`manipulation` strings record verified source or identity grouping and method.
Use JSON `null` or omit these fields when the metadata is unavailable. The
report represents both forms as `null`.

This sample refers to a fictional controlled fixture.

```json
[
  {
    "sample_id": "fixture-001",
    "video_path": "fixtures/blank.mp4",
    "label": "Real",
    "dataset": "controlled-fixtures",
    "split": "test",
    "source_group": null,
    "manipulation": null
  }
]
```

Manifest validation rejects duplicate JSON keys, extra or missing fields,
malformed values and duplicate IDs. Paths use forward slashes and cannot
contain absolute roots, drives, traversal, Windows device names or
alternate-stream syntax. Duplicate paths are checked case-insensitively
before and after link resolution. Resolved paths must stay within the
configured dataset root at validation and dispatch. Use a stable local
directory during a run. These checks do not defend against concurrent
filesystem changes or identify byte-identical files at different paths.
Verify publisher labels, subset provenance and content-level duplicates
before freezing a real manifest. Missing or unsupported files with safe
paths are recorded as sample outcomes.

From the repository root, the pretrained CLI can be invoked after approval
of an actual benchmark run and local provisioning of the pinned artifacts.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_benchmark `
  .development/benchmark/manifest.json .development/benchmark/videos `
  .development/benchmark/report.json --data-kind benchmark
```

The output parent directory must exist. The CLI creates a new JSON file
and requires an explicit data kind, `benchmark` or `controlled_synthetic`.
Optional `--frames` accepts 1–32. `--yunet` and `--artifacts` point to local
artifacts and default to the project caches. The CLI verifies the pinned
YuNet digest and uses the classifier's existing artifact verification. It
does not fetch files. For a model-free run, call
`src.benchmark_evaluation.evaluate` with an injected processor or with
a `VideoDetectionPipeline` built from test detector and classifier doubles.
Pass explicit model provenance and `data_kind="controlled_synthetic"`.
The CLI data-kind flag describes the inputs and does not switch backends.

## Outcomes and report format

The version 1 JSON document contains `manifest` with the filename and SHA-256
of the exact input bytes, `dataset_splits`, `model`, `configuration`,
`environment`, `timing`, `summary` and `results`. The model record includes
the classifier identifier and revision and, for the CLI, the pinned YuNet
identifier, revision and digest. Configuration includes data kind, frame
count, threshold, decision rule, aggregation and processing order.
Environment records the platform, Python and relevant package versions.
The digest identifies the manifest bytes. It does not attest to video bytes
or publisher access.

Each result contains the normalized manifest entry under `sample` and its
status, prediction, aggregate scores, frame and face counts, detection
coverage and latency. The report retains one row per entry after a completed
run. Four statuses apply.

| Status | Meaning |
| --- | --- |
| `predicted` | A successful result with aggregate scores and a Real or Fake decision. |
| `no_face` | A successful sample with no detected face to score. Prediction and scores are null. |
| `invalid_input` | Missing file or a Phase 6 video validation or decode failure. |
| `execution_failure` | A Phase 6 detector, crop or classifier inference failure. |

Recoverable errors retain their exception type and message. A failed
pipeline call has null prediction, scores and frame counts because Phase 6
returns results only after a complete call. Artifact and model initialization
failures, unsafe manifests, unexpected exceptions and output errors stop the
run. The CLI assembles the report before writing and does not checkpoint or
resume interrupted runs. A write error can leave an incomplete file. Treat
only complete, parseable reports reconciled against the manifest as results.

Per-video latency is monotonic wall time around the Phase 6 call including
decode, detection and classification. The report gives min, median and max
with counts overall and by status. It also reports model initialization
time when available and total evaluation wall time before report assembly.
Output keys have stable ordering. Row order follows the manifest. Observed
time and environment values can differ between runs.

## Metrics

Fake is positive. The 2×2 matrix uses true labels as rows and predicted
labels as columns, with both axes ordered Real, Fake. Its entries are
`[[TN, FP], [FN, TP]]`. The report gives no-prediction counts by true
class beside the matrix. Let `C` be the number of predictions and `N`
the entire manifest size.

| Metric | Numerator / denominator |
| --- | --- |
| Prediction accuracy | (TP + TN) / C |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2TP / (2TP + FP + FN) |
| End-to-end correct rate | (TP + TN) / N |
| Prediction coverage | C / N |
| No-face abstention rate | No-face count / N |
| Invalid-input rate | Invalid-input count / N |
| Execution-failure rate | Execution-failure count / N |
| Per-class prediction coverage | Predictions for that true class / its manifest support |

Metrics include numerator, denominator and value. A zero denominator
yields a null value. Failed and abstained rows contribute to full-manifest
denominators and do not contribute to TP, TN, FP or FN. Per-video frame
coverage is classified frames divided by sampled frames.

## Verification scope and next gate

Batch 7.2 uses controlled fixtures and test doubles. Evaluation depends on
authorized dataset access, verified terms and labels, a frozen cohort, and
supervised local execution under the accepted resource limits. The CLI
does not apply OS process limits or decoder timeouts. Batch 7.3C later evaluated the validated DF26 subset described below. Small samples, source
dependence, image-to-video domain shift, unknown training overlap and
uncalibrated scores limit interpretation.

## Authorized dataset run checklist

1. Record publisher permission, the dataset revision, label evidence and
   the deterministic selection seed. Verify source rights, unique clip
   paths and content hashes. Before freezing the manifest, check that
   the clips decode through the Phase 6 sampler. Record exclusions and
   their reasons. Keep the media, manifest and per-clip evidence private.
2. Freeze the manifest and clip SHA-256 list. Use the default eight
   requested frames, approved local artifacts and inclusive 0.50 Fake
   threshold. Record manifest and model identities before scoring.
3. After execution is authorized, use the CLI invocation above inside
   the separately reviewed Windows resource supervisor. For the
   planned 24-video cohort, use 12 serial two-video shards with a
   4 GiB available-RAM preflight, two logical CPUs, a hard 2 GiB process
   commit cap, a 120-second worker deadline and a 1 GiB available-RAM
   watchdog. The maximum is 160 classifier calls per shard and 1,920
   for the cohort. The evaluator itself does not enforce these OS limits.
4. Reconcile every frozen manifest row, including failures and
   interrupted or unattempted entries, in the combined run record.
   Recompute metrics from per-video outcomes across the full manifest.
   Keep unobserved timings null and publish only permitted results.

## Phase 7 infrastructure review

The accepted evaluator and fixed protocol carried forward to the authorized DF26 run.

- DF26 acquisition was initially deferred. The owner later authorized local academic
  evaluation within the approved scope. Individual upstream provenance and rights remain unverified.
- SDFVD v1 is unsuitable for the approved transfer budget. Its official
  ZIP is 173.6 MiB, against a 100 MiB cap. A selective transfer route and
  the underlying stock-asset permissions were unverified.

The controlled fixture used scripted video results and a deterministic
clock. Six of 11 rows yielded predictions and four were correct.
Prediction accuracy was 4/6, end-to-end correct rate was 4/11, and
coverage was 6/11. These calculations verify outcome accounting.
The actual pretrained DF26 run is reported separately below.

## Actual DF26 benchmark | Batch 7.3C

The pinned YuNet and CPU ViT scored a frozen, balanced subset of 12 genuine
and 12 matched AI-generated videos. The run used DF26 revision
`a0f2408b74048faf13b1a26e05be768789a2a29e` and evaluator commit `0075d6d`,
with eight requested frames and an inclusive Fake score threshold of 0.50.
All 24 entries were retained. [DF26 dataset and terms](https://huggingface.co/datasets/DF26/DF26)

| True label | Predicted Real | Predicted Fake | No prediction |
| --- | ---: | ---: | ---: |
| Real | 6 | 6 | 0 |
| Fake | 6 | 6 | 0 |

| Metric | Result |
| --- | ---: |
| Accuracy among predictions | 12/24 (50%) |
| Fake precision | 6/12 (50%) |
| Fake recall | 6/12 (50%) |
| Fake F1 | 12/24 (50%) |
| Prediction coverage | 24/24 (100%) |
| End-to-end correct rate | 12/24 (50%) |

There were zero no-face abstentions, invalid inputs and execution failures.
All 192 sampled frames were classified, with 192 classifier calls. Median
wall time per video was 2.869 s (range 2.667-3.432 s), including decoding,
detection, cropping and classification. Classifier calls took 55.216 s
in total, averaging 0.288 s per call. Twelve serial two-video workers
completed in 13.375-15.250 s each, including startup. Peak worker process
commit was 1,112,363,008 bytes under the 2 GiB cap.

The measured accuracy equals the 50% always-one-label baseline for this
balanced cohort. The sample is small and paired by source, with three
open-weight image-to-video generators and a narrow talking-head domain.
The classifier was trained on still images. Exact training-data overlap
and individual upstream media provenance and rights are unverified.
Scores are uncalibrated, and the fixed threshold was applied without tuning.
These measurements describe the selected cohort and local Windows CPU
configuration. They establish no general accuracy or runtime guarantee.

Batch 7.3C received independent acceptance with zero blocking findings
within the recorded benchmark scope. The recorded outcomes were reconciled
and aggregate metrics recalculated. The acceptance covers this recorded
run. A fresh independent execution is unconfirmed. Only aggregate
benchmark evidence is published. Media, extracted frames, private
manifests and clip-level records remain local and Git-ignored.
