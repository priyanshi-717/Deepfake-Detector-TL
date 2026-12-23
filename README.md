# Deepfake Detector

## Goal
A web app that takes an image or short video and predicts whether
the face is real or AI-manipulated, with a confidence score.

## Proposed approach
1. Extract frames from videos using OpenCV.
2. Detect and crop faces.
3. Classify each face with a pre-trained HuggingFace model.
4. Combine frame scores into one result.
5. Show the result in a Streamlit app.

## Status
Initial proposal. Methodology may change as I learn and test.


