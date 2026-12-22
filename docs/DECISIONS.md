# Engineering decisions

These are project engineering choices. See the [club requirements](CLUB_REQUIREMENTS.md) for the original requirements, mentor instructions, and deviations awaiting confirmation.

Phase 2 uses OpenCV YuNet 2023mar on CPU with a pinned, checksum-verified download. It uses the existing dependency and built-in NMS. Detecting at bounded resolution lowers inference work and can make small faces harder to detect. Cropping uses original pixels and a copied array per face. See the [Phase 2 record](phases/PHASE_02.md).

| Decision | Reason and trade-off |
| --- | --- |
| CPython 3.11 in a project-local `.venv` | Uses an installed interpreter matching the preferred version and isolates project packages. The system default was 3.13.3. Use the venv interpreter explicitly in commands. |
| Headless OpenCV and NumPy | Supports array and media processing without desktop GUI dependencies. The full OpenCV wheel would enable desktop preview windows, while the planned UI runs in a browser. |
| CPU-first setup and optional ML dependencies | Phase 0 used only the preprocessing stack. December 18 Batch B adds a separate local Windows CPU stack for Week 1 smoke tests. [Phase 3](phases/PHASE_03.md) selected a pinned safetensors ViT and verified it with the existing CPU stack. Public deployment remains unapproved. See [Week 1 local ML setup](WEEK_1_ML_SETUP.md). The separate [Colab demonstration](COLAB_WEEK_1.md) uses its runtime packages and executes on CPU. |
| Pinned direct dependencies in `requirements.txt` | Keeps the README's pip workflow and permits easy rebuilds. A full lockfile would fix all resolver choices, with additional maintenance. The Phase 0 report records the resolved environment. |
| Minimal `src` package and pytest config | The import test provides a check for the future source entry point. The preprocessing subpackage starts with its first real implementation. Publishing metadata and a build backend can wait for a packaging need. |
| Synthetic smoke tests and bounded integration | Routine tests use synthetic inputs and temporary checkpoints. Separate local runs exercise approved artifacts under a resource cap. [Phase 4](phases/PHASE_04.md) records compatibility and startup overhead. |
| Verify and load the same checkpoint bytes | Size and digest checks bind the bytes consumed by the local parsers. The raw weight file temporarily occupies memory during CPU initialization. Callers reuse the loaded model across crops. |
| Loopback image app with session-local results | Streamlit caches the model pipeline and a lock. The lock serializes inference and keeps YuNet input-size updates isolated. Upload and decoded dimension limits bound the per-session image and crop sizes. See [Phase 5](phases/PHASE_05.md). |
| Phase 1.1 image contract: JPEG/PNG, RGB uint8 HWC, 10 MiB encoded, 12,000-pixel side and 40 MP decoded limits | Supports path and upload-byte inputs through one decoder. Signature checks prevent trusting extensions alone. Grayscale is replicated and alpha discarded for a simple three-channel model boundary. Dimension limits are checked after decode and therefore do not prevent decoder allocation or decompression bombs. |
| Phase 1.2 local video contract: MP4/AVI, 50 MiB, estimated 60 seconds, 32 samples, 1,920-pixel side, 2,073,600 pixels, 3,600 sequential reads | Keeps this CPU-first milestone small and bounded while supporting common local containers. OpenCV-reported metadata remains untrusted; sequential decoding avoids unreliable repeated seeks but does not prove integrity beyond the last target. Duration/timestamps assume constant FPS. These controls are not a sandbox for hostile media. |
| Preserve the upstream README and contribution guide | Maintains the original requirements and keeps the Phase 0 audit in dedicated docs. Refresh the README before a weekly PR. |

Dependency references include [OpenCV headless wheel metadata](https://pypi.org/project/opencv-python-headless/4.12.0.88/), [NumPy 2.2.6](https://pypi.org/project/numpy/2.2.6/), and [pytest 8.4.2](https://pypi.org/project/pytest/8.4.2/). See the [Phase 0 report](phases/PHASE_00.md) for the local resolver and runtime checks.
