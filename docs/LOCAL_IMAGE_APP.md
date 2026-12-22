# Local image app

The Streamlit application accepts one JPEG or PNG and displays model
predictions and raw Real/Fake scores for each retained face. A tie means
the named scores are equal. A no-face result has no prediction.
The scores are uncalibrated and cannot establish image authenticity.

## Windows x64 setup

Use the project-local CPython 3.11 virtual environment. From the project
root, install the preprocessing, CPU inference and application requirements
in that order:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-app.txt
.\.venv\Scripts\python.exe -m pip check
```

When adding the app to an existing environment, review the resolver's
`--dry-run` plan first to preserve the installed baseline. Batch 5.2
verified Streamlit 1.68.0 with the existing Windows CPU environment.

From the project root, launch the app and open the loopback address shown
in the terminal:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The project configuration binds to `127.0.0.1` and disables Streamlit usage
statistics. The default address is `http://127.0.0.1:8501`.

## Local artifacts and verification

The app loads models lazily when **Analyze Image** is first used. A real
analysis requires the YuNet ONNX file at
`models/yunet/face_detection_yunet_2023mar.onnx` and the three pinned ViT
files under `.development/batch_3_3/artifacts/`. See the
[YuNet contract](phases/PHASE_02.md) and
[ViT manifest and setup](phases/PHASE_04.md). The production adapters load
local artifacts. The app has no automatic model download or remote inference.

Batch 5.2 verified the UI with lightweight substitutes. Batch 5.3 separately
authorized and completed a controlled local run with the real YuNet and
pinned ViT. The model's mentor approval and applicability to upper-year
students remain unconfirmed.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_app.py tests/test_image_pipeline.py
```

AppTest supplies encoded synthetic uploads and substitutes model
dependencies while exercising the accepted pipeline. A review-only
browser harness also injects lightweight dependencies for its screenshots.

## Controlled real-model verification

See the [Phase 5 record](phases/PHASE_05.md) for all three actual screenshots,
independent review coverage and closure status.

On December 22, 2026, production `app.py` ran offline on loopback under
two logical CPUs, a 2 GiB process commit cap, a 120-second deadline and
a 1 GiB available-RAM watchdog. The verified public NASA astronaut
fixture yielded one crop with Real `0.983928800` and Fake `0.016071167`.
The crop matched [Phase 4](phases/PHASE_04.md), and the two named scores
matched within `1e-5`. Repeating the analysis yielded the same scores.
A black image returned no faces and skipped classification. A composite
with the same portrait twice yielded two Real predictions, each with
Real `0.985036671` and Fake `0.014963255`. Composite crop coordinates
differed from the single-image crop.

The detector and classifier each initialized once. Classifier initialization
took 5.619 s and four per-face classification calls took 331.353 to
456.183 ms. The server peaked at 1,152,888,832 bytes of process commit.
These are measurements from one local application run. Prediction applies
to the individual face crops. Benchmark accuracy and calibration remain
unmeasured, training normalization is unresolved, and public deployment
still requires licensing clearance and separate authorization.

## Image and session limits

The upload is limited to 4 MiB. Pillow checks the format and header
dimensions before OpenCV decodes the pixels. The app allows at most
2,048 pixels per side and 2 million pixels total. YuNet retains up to
10 faces. A full-size RGB image occupies about 6 MB. The original and
10 full-size-overlapping crop copies would occupy about 66 MB of RGB
array storage, excluding decode temporaries, display data and model
memory. These limits bound input and result sizes for local use.

The cached resource holds only the pipeline and its lock. Image results
remain in the originating Streamlit session. Changing or removing the
upload or failing an analysis clears predictions. The app writes no
upload or result files. Streamlit holds uploads and rendered media in
memory to serve the session.
