# Deepfake Detector

A web app that takes an image or short video and predicts whether the faces in it are real or AI-manipulated, with a confidence score.

**Contributor:** Paramhans Mishra (@theunbeatableunbroken)

## Proposed approach
1. Extract frames from videos using OpenCV.
2. Detect and crop faces using MediaPipe.
3. Classify each face with a pre-trained Hugging Face model.
4. Average the scores across frames for video results.
5. Show the results in a Streamlit app.

## Roadmap
- [ ] Week 1: Frame extraction and face cropping
- [ ] Week 2: Image detector app
- [ ] Week 3: Video analysis and model evaluation
- [ ] Week 4: Deployment and demo video

*This is an initial draft and may change.*