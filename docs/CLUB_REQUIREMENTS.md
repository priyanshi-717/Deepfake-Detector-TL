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

The internal Week 1 schedule is December 14 image processing, December 15 video processing, December 16 face detection, December 17 face extraction and edge cases, December 18 integration and testing, December 19 PyTorch/CNN/ViT foundations plus Colab compatibility and README preparation, and December 20 as a provisional Week 1 PR target. These are planning dates, not authorization to start a task. The CPU-first local sequence remains an engineering choice; mentor acceptance is unconfirmed.

## Mentor instructions and confirmed deadline

- Work independently on `feature/24117073-Mansi`. Push regularly to the fork, update the README before each weekly PR, and open one PR per week with completed work targeting the original repository's `main`. Direct upstream pushes and PR merges are forbidden.
- The final deadline is **January 10, 2027**. Official intermediate submission dates are unconfirmed.

## Optional enhancements

- Compare models and assess robustness if time permits. Explainability, uncertainty handling, and fine-tuning are optional. The project roadmap does not schedule fine-tuning.

## Project engineering choices

- Phase 0 uses a local CPU-first Python environment and defers installation of PyTorch and Transformers to model research in Phase 3. The Week 1 media and face-processing milestone remains in the project roadmap.
- The README permits Streamlit or Gradio in its overview and calls for Streamlit in the Week 2 MVP. The project selects Streamlit.

## Unconfirmed requirements and deviations

- The README's Week 1 setup names Colab, PyTorch, and Transformers. The local Phase 0 setup and later dependency installation depart from that sequence. Mentor acceptance of this deviation is unconfirmed.
- MediaPipe, MTCNN, model checkpoints, benchmark subsets, and free hosting providers mentioned in the README are starting points. Selection and feasibility checks belong to their respective phases.

Evaluation criteria are completeness, implementation, innovation, understanding and authenticity, and proper documentation.
