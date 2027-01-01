# Phase 4 — Local pretrained classifier inference

Batch 4.1 implemented the CPU classifier and passed independent source review.
Batch 4.2 verified the public API with the approved checkpoint on Windows.
The independent Batch 4.2 review accepted Phase 4 within the approved local CPU inference scope.

## Public API

```python
from src.classifier import FaceClassifier

classifier = FaceClassifier()  # Construct once for multiple crops.
result = classifier.classify(face_crop.image)
print(result.real_score, result.fake_score)
```

`FaceClassifier(artifact_dir=...)` accepts an optional local path. The default
cache is `.development/batch_3_3/artifacts/` under the project root. It needs
the [three pinned files](PHASE_03.md) `config.json`,
`preprocessor_config.json`, and `model.safetensors`. See the
[optional Windows CPU ML setup](../WEEK_1_ML_SETUP.md).

Pass one nonempty HWC RGB `uint8` NumPy array with exactly three channels.
Limits match image preprocessing at 12,000 pixels per side and 40 million
pixels total. The frozen `ClassificationResult` contains two softmax scores.
Index 0 is fake and index 1 is real. Scores sum to one within floating-point tolerance.

## Package and local loading

- `artifacts.py` pins `shunda012/vit-deepfake-detector` at revision
  `2e4603843cfc4f3458cfe3f672cdb22869c89a3e`. It verifies the exact sizes and
  digests of the three files before parsing. The loaders consume the verified
  bytes, so replacing a file after the check cannot change the parsed input.
- `model.py` constructs the built-in ViT classes, checks the architecture
  and label map, validates state keys, shapes and dtypes, then loads the
  safetensors state strictly into the 85,800,194-parameter FP32 CPU model.
  Initialization is local. It uses no pickle, remote model code or automatic
  downloads. The classifier loads once per instance and uses evaluation mode.
  The preprocessing package can be used without importing the optional ML runtime.
- `inference.py` applies the shipped bilinear resize to 224×224, rescales by
  1/255, and normalizes each RGB channel with mean and standard deviation 0.5.
  It validates finite CPU FP32 pixels with shape `(1, 3, 224, 224)` and
  finite two-class logits and scores. It uses `torch.inference_mode()` and
  disables CPU autocast.
- `errors.py` defines `ArtifactError`, `ModelLoadError`, and `InferenceError`.
  Invalid crop types raise `TypeError`. Invalid crop shapes, dimensions or
  dtypes raise `ValueError`.

## Verification

Batch 4.1 passed 41 focused tests locally. Independent review checked the
19-entry archive, all five classifier modules and the tests, with 25 passes,
zero failures and 16 expected optional-ML skips. The tests cover artifact
integrity, crop and model validation, strict loading with a tiny safetensors
checkpoint, RGB normalization, score mapping, instance reuse and failure paths.
Batch 4.2 passed all 133 tests locally with offline flags, zero failures and
zero skips. `pip check` and `git diff --check` passed.

The independent Batch 4.2 reviewer verified the 51-entry archive, classifier
source, configuration hashes, Python syntax, integration evidence, score
consistency and resource measurements. The reviewer verified the archived
local result of 133 passes. Unavailable dependencies and a dependency
download timeout blocked a fresh independent regression run.

The Windows integration used one public classifier and the original 31×49
synthetic RGB crop with channel values `[0, 64, 255]`. It also classified the
151×119 YuNet crop from the verified NASA astronaut fixture. The supervisor
used two logical CPUs, two Torch intra-op threads, a 2 GiB process commit cap,
a 120-second deadline and a 1 GiB available RAM watchdog at approximately
50 ms intervals. The first preflight stopped before launching the worker
with 3,306,426,368 bytes available. The retry passed the 4 GiB RAM and
1 GiB scratch minimums with 4,568,072,192 and 155,024,121,856 bytes respectively.
Minimum sampled available RAM was 3,867,688,960 bytes.

| Input | Fake score | Real score |
| --- | ---: | ---: |
| Synthetic RGB | 0.359471053 | 0.640528977 |
| NASA astronaut face crop | 0.016071167 | 0.983928800 |

Both named scores matched the rounded [Phase 3 references](PHASE_03.md)
within `1e-5` absolute per score. Scores were finite, in `[0, 1]`, and
summed to 1 within `1e-6`. Three warm-up and ten timed portrait calls matched
the initial portrait scores within `1e-6` absolute per score.

| Measurement | Observed |
| --- | ---: |
| Public classifier initialization | 5.661558 s |
| Classification latency, median / maximum | 343.544 / 600.155 ms |
| Peak working set | 1,003,548,672 bytes |
| Peak process commit | 1,110,388,736 bytes |
| Current commit immediately after initialization | 767,311,872 bytes |
| Supervised worker elapsed | 15.281 s |

Initialization includes artifact reads and checks, lazy ViT imports,
construction and strict loading. Base imports and thread setup took 2.720041 s
separately. Classification includes validation, preprocessing, model inference
and score extraction. Image decode and face extraction were outside the
timed calls. This is one local run with the OS cache left as found.

The raw 343,223,968-byte checkpoint temporarily occupies memory while the
loader consumes the verified bytes. The run reached both memory peaks by the
end of initialization. Peak commit exceeded current commit immediately after
initialization by 343,076,864 bytes, a process-wide difference that includes
transient runtime allocations. The worker exited successfully within the cap.
OpenCV reported an embedded sRGB profile warning and decoded the portrait.

## Open questions and Phase 5

The publisher describes ImageNet training normalization, while the shipped
processor uses the 0.5 transform. The published evaluation transform remains
unresolved. Benchmark accuracy and score calibration remain unmeasured.
Public deployment awaits the upstream license and notice verification
documented in [Phase 3](PHASE_03.md).

After authorization, Phase 5 should decode one JPEG or PNG through the
existing image loader, extract RGB crops with YuNet, and reuse one classifier.
The image UI should handle invalid uploads, absent or multiple faces,
unavailable artifacts and inference errors. Display the two values as model
scores, document the local artifact setup and verify the image path end to end.
