# Club requirements

The original [README](../README.md) defines the technical deliverables. The original [contribution guide](../Contributing.md) defines the repository workflow. The later mentor instructions add individual ownership and submission rules.

## Explicit club requirements

- Detect faces and classify images and short videos as Real or AI-Manipulated with scores. For video, sample frames and aggregate results over time.
- Build a Streamlit upload app and deploy it on a free host. Assess the detector on a small public benchmark and report accuracy, a confusion matrix, and examples of failure modes.
- Document the pipeline and accuracy in the GitHub repository and produce a two-minute demo video.
- Work from a fork and a separate branch. Make meaningful commits, push to the fork, and submit PRs to the original repository. Include a contribution summary, changed files, test results, and screenshots where applicable. Keep credentials, keys, and private datasets out of submissions.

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
