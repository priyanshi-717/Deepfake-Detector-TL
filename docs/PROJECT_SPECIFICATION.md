# Project specification

Mansi is developing an individually evaluated college project with AI assistance. The application will take an image or short video, extract relevant faces, and show model scores for potential manipulation.

## Required scope

- Use OpenCV for image and video preprocessing. Detect and extract faces automatically.
- Run a pretrained classifier and return image and video Real/Fake scores. Video inference will use sampled frames and a documented aggregation rule.
- Evaluate against a licensed public benchmark subset. Record dataset selection, model version, thresholds, accuracy, a confusion matrix, and observed failure modes.
- Deliver an interactive Streamlit app, a free cloud deployment, a documented repository, and a two-minute demo.

Evaluate model comparison, robustness, explainability, and uncertainty after required deliverables are on track. The project proposes local CPU-first inference, avoids paid APIs and unnecessary infrastructure, and requires no training or fine-tuning. Validate checkpoint provenance, licensing, and compatibility during Phase 3. Phase 0 uses synthetic data and downloads only development dependencies.

See the [club requirements](CLUB_REQUIREMENTS.md) for evaluation criteria and the [roadmap](ROADMAP.md) for milestone scope.
