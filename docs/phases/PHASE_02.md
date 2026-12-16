# Phase 2 — Face detection and extraction

Implemented and verified locally on December 16, 2026. External review, revision PDF, commit, push, and the first weekly PR are pending.

## Detector and provenance

YuNet uses `FaceDetectorYN` with the OpenCV DNN backend and CPU target. It reuses OpenCV 4.12.0. MediaPipe and MTCNN would add dependencies. Haar cascades were another option. YuNet provides confidence scores and built-in non-maximum suppression in the existing runtime. Detector accuracy comparisons remain future work.

- Model: OpenCV Zoo `face_detection_yunet_2023mar.onnx` (March 2023, full precision), pinned at `f12e12798e8314f7c074a6656816c048dcc95b7a`. [Git LFS pointer](https://raw.githubusercontent.com/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) · [ONNX download](https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx)
- Installed size: **232,589 bytes**. SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`, verified against the official pointer.
- License: MIT, copyright 2020 Shiqi Yu. Include the copyright and permission notices with copies or substantial portions. [Bundled notice](../licenses/YUNET-MIT.txt) · [Pinned upstream notice](https://raw.githubusercontent.com/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/LICENSE)
- `.\.venv\Scripts\python.exe scripts/setup_yunet.py` explicitly installs weights and the original license in ignored `models/yunet/`. The runtime and tests only use local files.

## API and geometry

- `FaceDetector(model_path=DEFAULT_MODEL_PATH, *, score_threshold=0.85, nms_threshold=0.30, max_input_side=640, max_faces=10)` loads once. Use one instance per thread or serialize calls because inference changes the backend input size.
- `detect(image)` accepts HWC RGB `uint8` arrays with three channels and returns a tuple of `FaceDetection(box, score)`. The limits are 12,000 pixels per side and 40 million pixels total. The box is integer `(left, top, right, bottom)` with exclusive right and bottom. Landmarks are internal.
- Scale by `min(1, max_input_side / max(W, H))`, round each output dimension, and keep both dimensions at least one. Use area interpolation when resizing, then convert RGB to BGR and set the actual backend size `(W', H')`. Convert YuNet `(x, y, w, h)` to edges, multiply x edges by `W/W'` and y edges by `H/H'`, floor the left/top, ceil the right/bottom, then clip. Separate ratios account for rounding.
- OpenCV uses the configured confidence and NMS IoU thresholds. The wrapper also checks the float32 confidence cutoff. It sorts by descending score then ascending box coordinates before applying the face limit. Invalid schema, non-finite values, out-of-range confidence, and OpenCV failures raise `FaceDetectionError`. Nonpositive and fully clipped boxes are discarded. Missing weights raise `FileNotFoundError`. An empty tuple indicates no face.
- `crop_faces(image, detections, *, margin=0.15)` returns `FaceCrop(image, detection, crop_box)` records with independent RGB arrays. Margin is a fraction from 0 to 1 per side, rounded up in pixels. Expand then clip. Degenerate, reversed, or non-integer boxes raise `ValueError`. Fully outside boxes are skipped. One-pixel crops are valid.
- `extract_frame_faces(frames, detector, *, margin=0.15)` yields `FrameFaces(frame_index, timestamp_seconds, faces)` for each sampled frame, including frames with zero faces.

## Verification

The baseline suite passed all 48 tests. The final suite passed **87 tests with zero failures and zero skips**. The project environment's pip check found no broken requirements. The optional real model checks loaded the verified checkpoint on OpenCV 4.12.0. A 96×64 blank RGB array returned zero faces. The 512×512 NASA Eileen Collins portrait returned one face, box `(178, 62, 269, 177)`, confidence **0.9323**, and crop box `(164, 44, 283, 195)`.

Credit NASA for the portrait, which is public domain per [scikit-image's fixture documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut). The [scikit-image v0.25.2 fixture](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/astronaut.png) lives in ignored `.development/phase_02_fixtures/astronaut.png`. Its SHA-256 is `88431cd9653ccd539741b555fb0a46b61558b301d4110412b5bc28b5e3ea6cb5`. Without local weights, both real tests skip. Without the portrait, only the positive test skips when weights are present.

The CLI saved one PNG from the portrait. A 512×512 MJPEG AVI made from six repeated copies at 5 FPS yielded three sampled frames (0, 3, 5) and three faces. The CLI saved two crops as requested by `--max-crops 2` and emitted timestamps 0.0 and 0.6 seconds. It writes JSON lines with per-crop metadata and actual totals, converts RGB to BGR for PNG encoding, and requires a fresh output directory. A repeat run against the existing image output directory failed with exit code 1 and preserved the PNG checksum.

## Limitations and next milestone

The smoke checks establish local behavior on a blank and a single portrait. Accuracy, difficult poses, occlusions, small faces, and real video motion remain unevaluated. Phase 1 codec and constant FPS limitations apply. Phase 1 retains the bounded sample while the CLI processes crops one frame at a time. An interrupted run can leave a partial output directory. No-face results provide no classification evidence. Phase 3 will research pretrained classifier provenance, licensing, CPU suitability, and input requirements after authorization.
