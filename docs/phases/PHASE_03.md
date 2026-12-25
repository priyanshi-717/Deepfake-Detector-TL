# Phase 3 — Pretrained classifier selection

Phase 3 compared pretrained facial manipulation classifiers, verified checkpoint provenance and input contracts, and ran bounded Windows CPU validation. **The project approved shunda012/vit-deepfake-detector for local Phase 4 development.** Production classifier integration and public deployment remain future work. Phase 3 closure awaits independent Batch 3.4 acceptance.

## Candidate comparison

| Candidate | Decision and trade-off |
| --- | --- |
| shunda012/vit-deepfake-detector | Selected. The 343 MB merged ViT checkpoint uses safetensors and the existing Transformers stack. Strict local loading passed. [Model card](https://huggingface.co/shunda012/vit-deepfake-detector) |
| nikokons/contrastive-deepfake-detector | Initial preference for its 141 MB EfficientNet-B4 checkpoint and reported cross-dataset evaluation. Requires an additional dependency and its restricted PyTorch archive loading remains untested. The MIT declaration leaves SBI implementation and checkpoint lineage unresolved. Deferred to Phase 8 subject to provenance and licensing resolution. [Model card](https://huggingface.co/nikokons/contrastive-deepfake-detector) · [SBI terms](https://github.com/mapooon/SelfBlendedImages/blob/master/LICENSE) |
| Official SBI FF-raw | Research comparison with published cross-dataset protocols and restricted research-use terms. [Repository](https://github.com/mapooon/SelfBlendedImages) |
| mahedi420/deepfake-vit-detector | Later ViT comparison with a timm dependency and PyTorch checkpoint containing optimizer state. [Model card](https://huggingface.co/mahedi420/deepfake-vit-detector) |
| HrutikAdsare/deepfake-detector-faceforensics | Later ViT comparison with gated artifacts and unresolved access terms. [Model card](https://huggingface.co/HrutikAdsare/deepfake-detector-faceforensics) |

Selection favored verified artifact integrity, strict loading, CPU feasibility, documented preprocessing and labels, and reuse of the installed stack. Published metrics cover different datasets and protocols.

## Approved artifact and input contract

Repository `shunda012/vit-deepfake-detector` at `2e4603843cfc4f3458cfe3f672cdb22869c89a3e`, total 343,225,085 bytes. [Pinned snapshot](https://huggingface.co/shunda012/vit-deepfake-detector/tree/2e4603843cfc4f3458cfe3f672cdb22869c89a3e)

| Artifact | Bytes | Digest |
| --- | ---: | --- |
| model.safetensors | 343223968 | SHA-256 `853fe87e9224f0c3cc04f24df87790af449f49f5e7a74a1b202b569c9678a015` |
| config.json | 743 | Git blob `f0ce03e96b80cee22ba0e00fc9886b2385404013` |
| preprocessor_config.json | 374 | Git blob `f18b670009683e48cac707d9efbf1ef53a3022d2` |

The merged LoRA ViT-B/16 uses `ViTForImageClassification` with 85,800,194 FP32 parameters, 12 layers, 12 heads, width 768, MLP width 3072 and 16-pixel patches. **Index 0 is fake and index 1 is real.** The shipped `ViTImageProcessor` accepts the project’s HWC RGB uint8 crop, resizes bilinearly to 224×224, rescales by 1/255 and normalizes each channel with mean and standard deviation 0.5. The project supplies RGB. The batch-one tensor is FP32 `(1,3,224,224)`.

Verified Windows runtime used CPython 3.11.18, PyTorch 2.10.0+cpu, Transformers 4.57.6, safetensors 0.8.0, Pillow 13.0.0, NumPy 2.2.6 and OpenCV headless 4.12.0.88. Installed supporting packages included torchvision 0.25.0+cpu and Hugging Face Hub 0.36.2.

## Controlled compatibility validation

The initial preflight stopped at 3,129,528,320 available RAM bytes, 1,165,438,976 bytes below the 4 GiB requirement. After the owner freed memory, the retry started with 5,084,598,272 available RAM bytes and 155,380,424,704 free scratch bytes, above the 4 GiB RAM and 1 GiB disk thresholds. All three pinned artifacts passed exact size and digest checks before loading.

An initial supervised launch stopped before model import because the Windows process handle lacked `PROCESS_SET_INFORMATION` for affinity. The corrected launch verified two-CPU affinity and a hard 2 GiB Job Object commit cap. The supervisor enforced a 120-second deadline and checked the 1 GiB system RAM stopping threshold roughly every 50 ms.

The harness used built-in local ViT classes and safetensors, checked every state key, shape and dtype, and loaded strictly on CPU. It used evaluation and inference modes, local paths and library offline flags. It loaded no pickle or remote model code. Numerical assertions verified RGB order and normalization, finite processor tensors and two-class logits, softmax bounds and sum, and correct label direction with controlled logits.

| Metric | Observed |
| --- | ---: |
| Imports | 7.698571 s |
| Cold local model load | 1.175087 s |
| Preprocessing median / maximum | 2.911 / 11.916 ms |
| Inference median / maximum | 299.884 / 303.737 ms |
| Peak working set | 1,028,141,056 bytes |
| Peak process commit | 1,453,268,992 bytes |
| Minimum sampled available RAM | 4,278,931,456 bytes |
| Supervised child duration | 15.031 s |

Three warm-ups and ten batch-one runs used the checksum-verified NASA astronaut YuNet crop. Inference timing excludes preprocessing, decoding and face detection. Cold loading excludes imports and file checks. The OS cache was not flushed. OpenCV reported an embedded sRGB profile warning and successfully decoded the portrait and extracted one face.

| Smoke input | Fake | Real |
| --- | ---: | ---: |
| Synthetic RGB | 0.359471 | 0.640529 |
| NASA astronaut face crop | 0.016071 | 0.983929 |

These scores provide compatibility evidence only. Classification accuracy and calibration remain unmeasured.

## Review, open questions and Phase 4

The independent reviewer inspected all seven Batch 3.3 archive entries, verified archive integrity, parsed the harness, matched both configuration blob hashes, reviewed loading, preprocessing and the resource supervisor, and reconciled both console logs with the report. The reviewer did not reproduce Windows execution or the actual model weight digest. Batch 3.3 was accepted.

The publisher describes ImageNet training normalization, while the shipped processor uses 0.5 mean and standard deviation. The transform used for the published evaluation remains unresolved. The model and initializer declare Apache-2.0. DeepFakeFace shows OpenRAIL metadata alongside an Apache-2.0 snippet. Verify applicable upstream terms and notices before public deployment. [Model card](https://huggingface.co/shunda012/vit-deepfake-detector) · [Initializer](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) · [Dataset metadata](https://huggingface.co/datasets/OpenRL/DeepFakeFace/blame/main/README.md)

After authorization, Phase 4 should reuse the verified local artifacts, retain strict safetensors loading, and apply the shipped transform once to each RGB uint8 crop. Validate absent or malformed inputs and artifacts, finite two-class scores and explicit label direction. Thresholds, calibration, video aggregation, evaluation and deployment have later gates.
