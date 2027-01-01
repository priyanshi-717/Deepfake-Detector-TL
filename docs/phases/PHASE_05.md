# Phase 5 | Local image deepfake detection application

Batch 5.4 and Phase 5 received final independent acceptance with zero blocking findings within the approved local CPU application scope. The reviewer verified all 57 archive entries, 25 Python files, unchanged application source and dependency manifests, and all three screenshots against the previously accepted evidence.

| Batch | Deliverable and evidence |
| --- | --- |
| 5.1 | Integrated the JPEG/PNG decoder, YuNet, crop extraction and classifier through an injected pipeline. Local regression passed 148 tests. Independent review accepted the model-independent pipeline. |
| 5.2 | Built the local Streamlit app and pinned its Windows dependencies separately. AppTest and a loopback browser run used substitutes for the model dependencies. Local regression passed 165 tests. Independent review accepted the app within that scope. |
| 5.3 | Exercised production `app.py` with real YuNet and pinned ViT under controlled local CPU limits. All three operational cases passed. Local offline regression passed 165 tests. Independent review accepted the run with zero blocking findings. |
| 5.4 | The documentation and actual-run screenshots passed final independent review. |

## Architecture and resource management

`ImageDetectionPipeline` composes the existing decoder, detector, cropper and
classifier. It retains decoded RGB, original-image detection and crop boxes,
copied crops and named scores in detector order. It returns no partial result
when a crop or inference fails. No faces means no classifier call. The app uses
the higher score for each face label and handles ties explicitly.

Pillow checks JPEG/PNG headers before OpenCV decoding. The app permits up to
4 MiB encoded, 2,048 pixels per side and 2 million pixels total. The decoded
preview is also checked. YuNet retains at most 10 faces. The app initializes
the cached detector and classifier only on analysis and serializes pipeline
access with a lock. Results are session-local and clear on upload changes or
analysis failure. [Architecture](../ARCHITECTURE.md) · [Windows setup](../LOCAL_IMAGE_APP.md)

## Actual application results

![One detected face in the NASA astronaut portrait](../images/phase_05/actual-astronaut.png)

**One face.** NASA public-domain astronaut portrait, documented in [Phase 2](PHASE_02.md).
The actual model displayed Real 0.9839 and Fake 0.0161. The crop was
`(164, 44, 283, 195)` in exclusive xyxy coordinates. It matched the Phase 4 input
crop and scores within `1e-5`. The repeated analysis returned identical scores.

![Black upload with an explicit no-face result](../images/phase_05/actual-no-face.png)

**No faces.** A synthetic black image returned no detections. The app cleared
the previous scores and skipped classification.

![Two detected face crops in a composite of the NASA astronaut portrait](../images/phase_05/actual-multiple-faces.png)

**Two faces.** A synthetic composite of two copies of the same NASA public-domain
portrait returned two crops, both labeled Real (Real 0.9850, Fake 0.0150).
Their crop bounds differed from the single-image crop. These scores concern
the face crops and do not establish whether the full image was edited.

## Controlled run and review

The December 22 run verified original RGB pixels, crop pixels, finite scores
in range summing to one within `1e-6`, model reuse and stale-result clearing.
The serving process used two logical CPUs, a 2 GiB hard commit cap, a
120-second deadline and a 1 GiB available-RAM watchdog. It exited after
18.046 s. The minimum sampled available RAM was 4,316,213,248 bytes. Browser
resources were accounted for separately before model serving. The original
4 GiB preflight failure is retained in the review evidence.

| Measurement | Observed |
| --- | ---: |
| YuNet initialization | 7.307 ms |
| ViT initialization | 5.619 s |
| Per-crop classification, four calls | 331.353–456.183 ms, median 371.112 ms |
| Peak serving process working set | 1,048,571,904 bytes |
| Peak serving process commit | 1,152,888,832 bytes |

The Batch 5.3 reviewer verified all 70 entries, parsed 29 Python files,
compared the app with Batch 5.2, inspected all three screenshots, ran the
evidence checker and recalculated score consistency, latency and resource
measurements. Fresh Windows real-model execution and full independent
regression were not reproduced. The archived local regression passed 165
tests. Batch 5.4 verifies documentation and screenshot integrity without
repeating model inference.

No genuinely deepfake face was evaluated. Benchmark accuracy, score calibration
and training normalization remain unresolved. The Week 2 WhatsApp instructions
addressed first-year students. Applicability to upper-year students and mentor
model approval remain unconfirmed. Public deployment awaits licensing clearance
and separate authorization.

The seventh revision PDF was prepared externally. Personal study remains pending.
The target branch for the next weekly PR remains unresolved. Local commit
authorization is pending.
