# Week 1 local ML setup

The optional environment targets Windows x64 with CPython 3.11. Use the project
`.venv` from the repository root. To create it, follow the
[Phase 0 environment setup](phases/PHASE_00.md). The preprocessing-only setup
continues to use `requirements.txt`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip --isolated install --index-url https://pypi.org/simple --only-binary=:all: --no-cache-dir --retries 0 --disable-pip-version-check -r requirements-ml.txt
.\.venv\Scripts\python.exe -m pip check
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_ml_smoke.py
.\.venv\Scripts\python.exe -m pytest -q -rs
```

The first command provisions the base packages on a fresh environment. The
existing Batch B environment already had those packages. The optional file
constrains resolution to the base pins and selects official Windows CPython 3.11
CPU wheels for PyTorch 2.10.0 and torchvision 0.25.0 by URL and SHA-256.
This is a supported pair in the [torchvision compatibility matrix](https://github.com/pytorch/vision#installation).
[Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/) supplies the
ViT API through the 4.57 series, which supports Python 3.11 and PyTorch.
See the [Transformers installation](https://huggingface.co/docs/transformers/v4.57.0/installation)
and [ViT reference](https://huggingface.co/docs/transformers/v4.57.2/model_doc/vit).
The direct dependencies are fixed. Pip resolves transitive dependencies from
PyPI, so this setup is a direct dependency pin set.

The CPU wheels total about 118 MB and the Transformers wheel adds 12 MB.
Allow roughly 140–160 MB of downloads including helper libraries and at least
1 GiB for temporary and installed files. The wheel URLs target this Windows
environment. The separate [Colab record](COLAB_WEEK_1.md) documents the
reviewed CPU notebook demonstration using Colab packages. Personal revision
study remains pending.

The smoke tests pass a synthetic PNG through the existing decoder, convert
RGB `uint8` HWC `(16, 16, 3)` to CPU `float32` CHW `(3, 16, 16)` in
`[0, 1]`, and add a batch dimension for NCHW `(1, 3, 16, 16)`. A small
CNN and a one-layer ViT built from a local configuration each check for finite
`(1, 2)` logits in evaluation and inference mode. Random initialization and
synthetic inputs make these checks suitable for interface verification only.
CPU latency and memory for production classifier workloads remain unmeasured.
The tests use no external model or configuration files. A broken import in a
complete ML installation fails the tests. With the optional packages absent,
the five ML cases skip. The two existing YuNet cases also have independent
local artifact requirements.

## December 18 verification

CPython 3.11.18 in the project venv resolved PyTorch `2.10.0+cpu`,
torchvision `0.25.0+cpu`, and Transformers `4.57.6`. NumPy `2.2.6`,
headless OpenCV `4.12.0.88`, and pytest `8.4.2` retained their base pins.
`pip check` found no broken requirements.

| Run | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| Base environment with the new tests, before ML installation | 87 | 0 | 5 |
| ML smoke tests after installation, Hub offline | 5 | 0 | 0 |
| Full suite after installation, Hub offline | 92 | 0 | 0 |

The five base-environment skips correspond to absent optional ML dependencies.
The existing YuNet tests passed locally using previously provisioned artifacts.
