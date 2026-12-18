# Deepfake Detection — Week 1

## WEEK1

This notebook implements the foundational video preprocessing and face extraction pipeline for a deepfake detection project. The objective is to extract facial regions from video frames for future classification using deep learning.

## Implementation

- Upload a sample video using Google Colab and verify that OpenCV can open it.
- Retrieve video dimensions, frame rate (FPS), frame count and duration.
- Extract frames at one-second intervals using timestamp-based seeking and save them as JPEG images.
- Inspect image array shape and pixel data type, and convert BGR images to RGB for visualization and face detection.
- Download the pretrained MediaPipe BlazeFace short-range model automatically.
- Detect faces using the MediaPipe Tasks Face Detector in VIDEO mode, with a minimum detection confidence of 0.5.
- Add 15% padding on each side of the detected bounding box, constrain coordinates to image boundaries, and save valid face crops separately.
- Draw bounding boxes and confidence scores on preview frames. Frames without detections produce no face crops; empty crops are skipped.
- Display the first six annotated frames and up to twelve cropped faces.

## Pipeline

```text
Input video → Frame extraction → Face detection → Face cropping → Saved face images
```

## Sample results

The saved notebook outputs record the following run:

| Property | Result |
| --- | --- |
| Input | `sample_video.mp4` |
| Resolution | 2160 × 4096 pixels |
| Frame rate | 25 FPS |
| Total video frames | 762 |
| Duration | 30.5 seconds |
| Extracted frames | 31 |
| Saved face crops | 31 |
| Image array shape | (4096, 2160, 3) |
| Pixel data type | uint8 |

Annotated frames and cropped face previews are displayed in the notebook. These results describe one recorded run, not a measurement of detection accuracy.


