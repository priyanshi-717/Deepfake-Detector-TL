# Club requirements

The original [README](../README.md) defines the technical deliverables. The original [contribution guide](../Contributing.md) defines the repository workflow. The later mentor instructions add individual ownership and submission rules.

## Explicit club requirements

- Detect faces and classify images and short videos as Real or AI-Manipulated with scores. For video, sample frames and aggregate results over time.
- Build a Streamlit upload app and deploy it on a free host. Assess the detector on a small public benchmark and report accuracy, a confusion matrix, and examples of failure modes.
- Document the pipeline and accuracy in the GitHub repository and produce a two-minute demo video.
- Work from a fork and a separate branch. Make meaningful commits, push to the fork, and submit PRs to the original repository. Include a contribution summary, changed files, test results, and screenshots where applicable. Keep credentials, keys, and private datasets out of submissions.

## Official project description supplied December 14, 2026

- **Week 1:** Set up Python, Google Colab, OpenCV, PyTorch, and Hugging Face Transformers; learn image tensors, CNNs, and Vision Transformers; load a sample video, extract frames, and crop faces with OpenCV/MediaPipe.
- **Week 2:** Run an open-source pretrained Hugging Face deepfake classifier on cropped faces and build a Streamlit image app showing Real/Fake confidence scores.
- **Week 3:** Sample frames from short videos, detect faces, classify and aggregate results over time, and evaluate on a small public benchmark subset with accuracy and a confusion matrix. Fine-tuning or model comparison is optional.
- **Week 4:** Deploy to Hugging Face Spaces or Streamlit Cloud, prepare a clear README, and record a two-minute demonstration.
- **Final deliverables:** End-to-end image and short-video face extraction and Real/Fake classification, a deployed web app, a GitHub repository with accuracy notes, and the demonstration video.
- **Confirmed final deadline:** January 10, 2027. Official intermediate deadlines remain unconfirmed.

Revised internal targets are December 16 for Week 1 computer vision foundations, December 23 for the image application, December 30 for video inference and evaluation, and January 10 for final submission. The December 16 authorization covers Phase 2 and preparation of the first weekly PR. Official intermediate deadlines remain unconfirmed. The CPU-first local sequence remains an engineering choice.

## Mentor instructions and confirmed deadline

- Work independently on `feature/24117073-Mansi`. Push regularly to the fork, update the README before each weekly PR, and open one PR per week with completed work targeting the original repository's `main`. Direct upstream pushes and PR merges are forbidden.
- The final deadline is **January 10, 2027**. Official intermediate submission dates are unconfirmed.

## Optional enhancements

- Compare models and assess robustness if time permits. Explainability, uncertainty handling, and fine-tuning are optional. The project roadmap does not schedule fine-tuning.

## Project engineering choices

- Phase 0 used a local CPU-first Python environment with preprocessing dependencies. December 18 Batch B adds the optional [Week 1 local ML setup](WEEK_1_ML_SETUP.md). The Week 1 media and face-processing milestone remains in the project roadmap.
- The README permits Streamlit or Gradio in its overview and calls for Streamlit in the Week 2 MVP. The project selects Streamlit.

## Unconfirmed requirements and deviations

- The [Week 1 Colab CPU demonstration](COLAB_WEEK_1.md) was independently reviewed. Personal revision study remains pending. Mentor acceptance of the local CPU-first sequence and PR #55 remains unconfirmed.
- MediaPipe, MTCNN, model checkpoints, benchmark subsets, and free hosting providers mentioned in the README are starting points. [Phase 3](phases/PHASE_03.md) records the classifier selection. [Phase 4](phases/PHASE_04.md) verified local CPU scoring on face crops and received independent acceptance within that scope. The [local image app](phases/PHASE_05.md) passed three controlled operational cases. The Week 2 WhatsApp instructions explicitly addressed first-year students. Applicability to upper-year students and mentor model approval remain unconfirmed. Public deployment has a later gate.

The [Phase 6 Python API](phases/PHASE_06.md) demonstrates local sampled video scoring and aggregation on generated clips. Independent acceptance covers controlled CPU operation. The [Phase 7 benchmark](phases/PHASE_07.md#actual-df26-benchmark--batch-73c) used the approved gated DF26 alternative. It reported 50% accuracy, precision, recall and F1 on 24 clips, with 100% coverage and a 2.869 s median pipeline time. The linked report includes the confusion matrix and limitations. Independent acceptance covers the recorded local run. Video dashboard integration and deployment remain pending.

Evaluation criteria are completeness, implementation, innovation, understanding and authenticity, and proper documentation.
