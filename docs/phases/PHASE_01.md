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

JPEG and PNG support depends on the installed OpenCV build. The checks do not impose a pre-decode pixel bound, constrain decoder CPU time, or provide a hardened untrusted-media sandbox. No tests use external media, datasets, or model weights. Phase 1.2 video decoding and bounded frame sampling are pending.
