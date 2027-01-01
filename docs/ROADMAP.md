# Development roadmap

Week numbers are planning milestones. Official intermediate submission dates are unconfirmed. The final deadline is **January 10, 2027**.

[Phase 6](phases/PHASE_06.md) received final independent acceptance with zero blocking findings within the controlled local CPU video inference scope. Revision PDF 08 was prepared externally. Phase 6 is committed locally at `73e599c`. The [Phase 7 DF26 benchmark](phases/PHASE_07.md#actual-df26-benchmark--batch-73c) received independent acceptance for the recorded 24-video run. Accuracy, precision, recall and F1 were 50%, coverage was 100%, and median pipeline time was 2.869 s per video. Video Streamlit integration remains scheduled for Phase 10.

Revised internal targets are December 16 for computer vision foundations, December 23 for the image application, December 30 for video inference and evaluation, and January 10 for final submission. Week 1 technical work includes the [Phase 2 pipeline](phases/PHASE_02.md), [local ML setup](WEEK_1_ML_SETUP.md), and [reviewed Colab demonstration](COLAB_WEEK_1.md). Personal revision study remains pending. [Phase 3](phases/PHASE_03.md) selected the local classifier. [Phase 4](phases/PHASE_04.md) implemented and locally verified the inference API. Phase 4 received independent acceptance for local CPU inference. [Phase 5](phases/PHASE_05.md) delivered the local Streamlit image MVP and passed controlled CPU evaluation. Phase 5 received final independent acceptance for the local CPU image application with zero blocking findings and was committed locally as `9eee599`.

| Week | Phase | Planned milestone |
| --- | --- | --- |
| 1 | 0 | Repository audit, isolated environment, synthetic smoke tests, and handoff |
| 1 | 1 | Image loading and validation, video decoding and frame sampling with OpenCV |
| 1 | 2 | Automatic face detection and extraction |
| 2 | 3 | Research pretrained classifiers and verify CPU, licensing, and input requirements |
| 2 | 4 | Implement the pretrained inference engine |
| 2 | 5 | Build the image detection MVP |
| 3 | 6 | Integrate sampled video inference and score aggregation |
| 3 | 7 | Evaluate on a public benchmark and report accuracy, confusion matrix, and errors |
| 3 | 8 | Compare models and assess robustness if feasible |
| 3 | 9 | Add explainability and uncertainty handling if feasible |
| 4 | 10 | Integrate image and video flows in the Streamlit dashboard |
| 4 | 11 | Test, optimize for CPU, and deploy a free demo |
| 4 | 12 | Finalize documentation, record the two-minute demo, and submit |

See the [Phase 0 report](phases/PHASE_00.md) for the environment setup and verified results.
