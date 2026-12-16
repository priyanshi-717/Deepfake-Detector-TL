# Phase 1: Media processing

## Phase 1.1 — Image processing

Implemented locally on December 14, 2026. External review is pending; Phase 1 remains incomplete until video processing and its verification are finished.

### Public API

- `load_image(path: str | os.PathLike[str]) -> numpy.ndarray`: reads a filesystem path, checking the file size before reading. A missing path raises `FileNotFoundError`; access and decode-policy failures raise `ImageProcessingError`.
- `decode_image(encoded: bytes | bytearray | memoryview) -> numpy.ndarray`: accepts encoded browser-upload bytes and uses the same format policy, decoder, validation, and conversion as path loading. Invalid input types raise `TypeError`.
- `ImageProcessingError(ValueError)`: identifies unsupported, empty, malformed, over-limit, or invalid decoded images.
- `MAX_INPUT_BYTES = 10 * 1024 * 1024`: compressed input limit of 10 MiB.
- `MAX_IMAGE_PIXELS = 40_000_000`: decoded width × height limit of 40 megapixels.
- `MAX_IMAGE_DIMENSION = 12_000`: decoded width or height limit of 12,000 pixels.

Both functions return a NumPy `uint8` array in HWC layout with shape `(height, width, 3)` and RGB channel order. The implementation accepts JPEG and PNG signatures regardless of filename extension, then requires OpenCV to decode the data successfully. OpenCV BGR is converted to RGB. Grayscale is expanded by replicating its channel three times. Four-channel images have alpha discarded without compositing. Unsupported channel counts and non-`uint8` decoded arrays are rejected.

### Validation and decisions

The encoded-byte limit is checked before decode (and a path's reported file size is checked before reading). The dimension and pixel limits are checked after OpenCV decoding because the decoder supplies the dimensions and channels. They bound downstream accepted images but cannot prevent large allocation during decoding or serve as a complete decompression-bomb/security boundary. There is no model-specific normalization or fixed resolution, face operation, video processing, or inference in this phase.

JPEG and PNG are explicitly gated by their leading signatures, not extensions. OpenCV decode/conversion exceptions are wrapped in `ImageProcessingError`, and failed or empty decodes do not return a sentinel. Path loading reads bytes with `pathlib`, which works around OpenCV's inconsistent handling of Unicode Windows paths. Path and upload inputs converge at `decode_image` to avoid divergent behavior.

### Verification

Baseline before implementation: `\.venv\Scripts\python.exe -m pytest -q` — 3 passed; `\.venv\Scripts\python.exe -m pip check` — no broken requirements.

Post-implementation: `\.venv\Scripts\python.exe -m pytest -q` — **17 passed, 0 failed**; `\.venv\Scripts\python.exe -m pip check` — **No broken requirements found**. Coverage includes valid PNG/JPEG, exact lossless RGB values, path/byte parity, grayscale and alpha policies, malformed/unsupported/empty/missing inputs, encoded size and both decoded limits, and a Windows path containing spaces and a non-ASCII character. The suite includes all three Phase 0 smoke tests.

### Limitations

JPEG and PNG support depends on the installed OpenCV build. The checks do not impose a pre-decode pixel bound, constrain decoder CPU time, or provide a hardened untrusted-media sandbox. No tests use external media, datasets, or model weights.

## Phase 1.2 — Video processing

Implemented locally on December 15, 2026. External technical review and the Phase 1 revision PDF are pending.

### Public API and data contract

`sample_video_frames(path, num_frames=16) -> VideoSample` accepts a local `str` or `os.PathLike` path. `VideoSample.frames` is an ordered tuple of `SampledFrame(image, frame_index, timestamp_seconds)` records; images are `numpy.uint8` HWC RGB arrays. `VideoSample.metadata` is `VideoMetadata` with backend-reported frame count, FPS, width, height, estimated duration, and actual sampled count. Reported properties are not independently verified. Duration is estimated as reported frame count / FPS. Timestamps are frame index / FPS, assuming constant frame rate; variable-frame-rate presentation times are unavailable through this contract. `select_frame_indices(frame_count, num_frames)` exposes the deterministic index calculation for independent use. Invalid input, unavailable required metadata, policy violations, and decode failures raise `VideoProcessingError`.

### Sampling and extraction

For `K = min(F, N)` samples from reported frame count `F`, the implementation selects rounded equally spaced positions over `[0, F-1]`: for `K > 1`, `i_k = round(k(F-1)/(K-1))`, `k=0..K-1`; for one sample it selects `floor((F-1)/2)`. This includes both endpoints for at least two samples and `F >= 2`; when `N > F`, every source index is returned once. Extraction decodes sequentially from frame zero through the last selected index, retaining selected frames only. This avoids backend-specific seek inaccuracies and full-video retention, at the cost of decoding intervening frames. At most 3,600 frames are attempted. Missing target frames fail clearly. This verifies the sampled path only: unvisited trailing frames and complete container integrity are not established.

### Input and resource policy

Local `.mp4` and `.avi` inputs are allowed, capped at 50 MiB, 60 seconds estimated duration, 32 requested samples (default 16), 1,920 pixels on the longer side, and 2,073,600 pixels per frame. The initial AVI `RIFF`/`AVI ` and MP4 `ftyp` signatures must agree with the extension; these lightweight checks are not a complete parser or security boundary. Required OpenCV-reported FPS, integral positive frame count and dimensions must be finite and valid. The estimated duration must fit policy. Decoded frames are checked for `uint8`, three BGR channels, configured dimensions and agreement with reported dimensions, then converted to RGB. No resizing, normalization, upload-byte support, face detection or model processing is done here.

OpenCV backend and codec availability vary by installation. A `finally` block releases `VideoCapture` after success and processing failures. File and sample limits bound application work and retained frames, but cannot prevent native decoder allocations, codec vulnerabilities or hangs. This is not sufficient for public untrusted uploads; decoder isolation/timeouts and upload hardening remain future app-integration work.

### Verification

Baseline before Phase 1.2: project environment pytest **17 passed**. Final verification on December 15 with `\.venv\Scripts\python.exe -m pytest -q`: **48 passed, 0 failed, 0 skipped**; `\.venv\Scripts\python.exe -m pip check`: no broken requirements; `git diff --check`: passed with only Git line-ending notices. Synthetic MJPEG AVI and MP4 (`mp4v`) writer/decode tests both ran and passed on the local backend. All fixtures are generated in pytest temporary directories; no external media is used. External technical review remains pending.
