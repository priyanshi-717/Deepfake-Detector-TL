# Phase 0 implementation and verification

Verified locally on December 13, 2026.

## Repository audit

The original checkout contained `README.md`, `Contributing.md`, and `.gitignore`. The initial working tree was clean. The active branch is `feature/24117073-Mansi` at `45e6c99194144d7d1c6530c284586a06898d33dc`, with no tracking branch configured. Git is 2.53.0.windows.1.

| Remote | Fetch and push URL |
| --- | --- |
| `origin` | `https://github.com/Mansi-Rajput05/Deepfake-Detector-TL.git` |
| `upstream` | `https://github.com/priyanshi-717/Deepfake-Detector-TL.git` |

The original README and contribution guide supplied the technical and workflow requirements. See [club requirements](../CLUB_REQUIREMENTS.md) for the requirements comparison and the [project specification](../PROJECT_SPECIFICATION.md) for the AI assistance disclosure.

## Environment

- Windows x64, build 26300, version 26H2. Intel Core Ultra 5 226V, eight logical processors and 16 GiB of installed RAM. Windows registers an Intel Arc 130V GPU. GPU compute was outside the CPU smoke test.
- The shell's default interpreter was CPython 3.13.3. A second PATH interpreter from MSYS2 reported Python 3.14.3. The `py` launcher was unavailable.
- The local venv was built from an existing CPython 3.11.18 installation. Its interpreter is `.venv\Scripts\python.exe` relative to the repository root.

| Installed distribution | Version |
| --- | --- |
| numpy | 2.2.6 |
| opencv-python-headless | 4.12.0.88 |
| pytest | 8.4.2 |
| colorama | 0.4.6 |
| iniconfig | 2.3.1 |
| packaging | 26.4 |
| pluggy | 1.7.0 |
| Pygments | 2.21.0 |
| pip | 26.3 |
| setuptools | 79.0.1 |

The December 13 correction pass rechecked this snapshot with `pip list`. The three direct dependency pins remain as recorded in `requirements.txt`. The pass used the existing environment without installing packages.

## Setup and checks

Run these PowerShell commands from the repository root. When prompted, enter the full path to an installed CPython 3.11 interpreter.

```powershell
$phaseBase = Read-Host 'Path to the CPython 3.11 executable'
& $phaseBase --version
& $phaseBase -m venv .venv
.\.venv\Scripts\python.exe -m pip --isolated --disable-pip-version-check install --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple --retries 0 --timeout 10 -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pip list
.\.venv\Scripts\python.exe -c "import sys, cv2, numpy, pytest; print(sys.version.split()[0], sys.executable); print('Isolated:', sys.prefix != sys.base_prefix); print('Imports:', cv2.__version__, numpy.__version__, pytest.__version__)"
.\.venv\Scripts\python.exe -m pytest -q
```

The first sandboxed install reported no available distributions. The approved retry resolved and installed prebuilt wheels from PyPI. `pip check` reported no broken requirements. The import command confirmed that the interpreter was isolated and reported OpenCV 4.12.0, NumPy 2.2.6, and pytest 8.4.2.

Pytest reported **3 passed, 0 failed**. It imported `src` from this checkout, checked a NumPy column sum, and converted a synthetic 2 × 2 color image into a grayscale array with the expected values, shape, and dtype.

```powershell
$phaseIgnored = @('.venv/Scripts/python.exe', '.env', '.env.local', '.streamlit/secrets.toml', 'credentials.json', 'service-account-local.json', 'local.pem', 'local.key', '__pycache__/probe.pyc', '.pytest_cache/v/cache/nodeids', '.cache/probe', 'data/raw/sample.mp4', 'dataset/sample.mp4', 'datasets/public/sample.mp4', 'artifacts/weights.onnx')
git check-ignore -v --no-index -- $phaseIgnored
git check-ignore --no-index -- .env.example
git status --short --branch --untracked-files=all
git diff --check
git diff --stat
```

All 15 ignore probes matched. The placeholder `.env.example` returned exit status 1 and is eligible for tracking. Git diff checks were clean. Tested on this Windows machine with CPython 3.11.18. Media decoding, face extraction, inference, benchmark scoring, deployment, and portability remain unverified.

The correction pass reran the import check, `pip check`, and the existing smoke suite. The isolated interpreter and imports worked, `pip check` found no broken requirements, and pytest reported **3 passed, 0 failed**.

## Public file inventory

| Path | Change |
| --- | --- |
| `.gitignore` | Extended ignore coverage for caches, datasets, common local secret files, and development-management files. |
| `pyproject.toml` | Configured pytest discovery in `tests`. |
| `requirements.txt` | Pinned three direct development dependencies. |
| `src/__init__.py` | Created the importable source package. |
| `tests/test_environment.py` | Added three synthetic smoke tests. |
| `docs/CLUB_REQUIREMENTS.md` | Recorded source requirements, mentor rules, and timing differences. |
| `docs/PROJECT_SPECIFICATION.md` | Defined the scope, constraints, and deliverables. |
| `docs/ROADMAP.md` | Mapped phases 0–12 to the four planning weeks. |
| `docs/ARCHITECTURE.md` | Documented the current foundation and proposed pipeline. |
| `docs/DECISIONS.md` | Recorded decisions, alternatives, and trade-offs. |
| `docs/phases/PHASE_00.md` | Recorded the Phase 0 audit, environment, commands, and results. |

The preprocessing subpackage is planned for the first Phase 1 implementation. See [decisions](../DECISIONS.md) for the rationale.
