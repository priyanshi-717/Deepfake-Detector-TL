# Deepfake Detector

A beginner-friendly project to explore computer vision and build a preprocessing pipeline for a future deepfake classifier. **The Week 1 code performs image/video processing and face detection only; it does not classify media as real or fake.**

## Week 1: Foundations and face extraction

### What is implemented

- Load images with OpenCV and inspect dimensions, array shape, and data type.
- Convert OpenCV BGR images to RGB.
- Resize images while preserving aspect ratio and create a centre crop.
- Convert an RGB image from HWC pixels to a CHW floating-point PyTorch tensor in the range [0, 1].
- Read a video and save frames at a time interval or fixed frame interval.
- Detect faces in images/video frames with OpenCV's pre-trained Haar Cascade detector.
- Draw bounding boxes, save cropped faces, and handle images with no detected faces.
- Run the complete pipeline: **video → frames → face detection → face crops**.

### Project structure

```text
Deepfake-Detector-TL/
├── week1/
│   ├── image_processing.py
│   ├── video_processing.py
│   ├── face_detection.py
│   └── run_pipeline.py
├── outputs/
│   └── README.md
├── requirements.txt
└── README.md
```

## Setup

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/naralask-sketch/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
python -m venv .venv
```

Activate the environment:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## How to run

Place your own permitted test image/video in the project folder (or provide its full path).

### 1. Image processing

```bash
python week1/image_processing.py --image path/to/image.jpg
```

The script prints the image dimensions and tensor information, then saves the original, RGB preview, resized image, and centre crop under `outputs/image/`.

### 2. Video frame extraction

Extract approximately one frame per second:

```bash
python week1/video_processing.py --video path/to/video.mp4 --every-seconds 1
```

Or extract every 30th frame:

```bash
python week1/video_processing.py --video path/to/video.mp4 --every-n-frames 30
```

Frames are saved under `outputs/frames/`.

### 3. Face detection on images

```bash
python week1/face_detection.py --input path/to/image.jpg
```

To process every supported image in a directory:

```bash
python week1/face_detection.py --input path/to/images/
```

The script saves annotated images and individual face crops under `outputs/faces/`. If no face is found, it reports that and still saves the annotated image.

### 4. Complete video-to-face pipeline

```bash
python week1/run_pipeline.py --video path/to/video.mp4 --every-seconds 1
```

Results are organised into `outputs/frames/` and `outputs/faces/`.

## Libraries used

| Library | Purpose |
| --- | --- |
| OpenCV | Image loading, colour conversion, resizing, video reading, frame extraction, Haar Cascade face detection, and saving outputs |
| NumPy | Image arrays and numerical operations |
| PyTorch | Demonstration of converting an image array into a tensor |
| MediaPipe | An alternative face-detection library to explore; this Week 1 baseline uses OpenCV Haar Cascades so the pipeline has fewer setup dependencies |

To experiment with MediaPipe separately, install it in a compatible Python environment with `pip install mediapipe` and compare its face boxes with the Haar Cascade results.

## Concepts to understand

### Pixels, arrays, and tensors

A colour image is a grid of pixels. In an 8-bit image, each colour channel usually has an integer value from 0 to 255. OpenCV loads colour images in **BGR** order. Many machine-learning libraries and visualisation tools expect **RGB** order.

An image array commonly has shape **(height, width, channels)**, also called HWC. Deep-learning models commonly use tensors with shape **(channels, height, width)**, or a batch shape **(batch, channels, height, width)**. The image script demonstrates the HWC-to-CHW conversion and scales pixel values to [0, 1].

### CNNs

A Convolutional Neural Network (CNN) applies learnable filters to local image regions. Early layers can learn simple patterns such as edges and textures; deeper layers combine them into more complex visual features. A classification head uses these features to predict a class.

### Vision Transformers

A Vision Transformer (ViT) divides an image into patches, converts the patches into tokens, and uses transformer self-attention to learn relationships between image regions. CNNs use local convolution operations, while ViTs use attention to combine information across patches.

### Pre-trained models

A pre-trained model has already learned useful visual representations from a large dataset. Reusing one can reduce training time and data requirements compared with training a model from scratch. A future project stage may evaluate a suitable pre-trained deepfake classifier; no classifier is trained in Week 1.

## Limitations and responsible use

- Haar Cascades are a traditional face detector and may miss faces or produce false detections, especially with profile views, poor lighting, occlusion, or unusual image sizes.
- A detected face is **not** evidence that the image is real or fake. Face detection and deepfake classification are different tasks.
- The current code is a preprocessing foundation, not a deepfake detector.
- Test only with media you have permission to use. Avoid committing private or sensitive images/videos.

## Outputs and screenshots

Generated files are kept out of version control because they depend on the media used for testing and may contain identifiable people. See [outputs/README.md](outputs/README.md) for the expected output layout. Add your own screenshots after running the scripts on permitted sample media.

## Learning resources

- [3Blue1Brown: Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)
- [PyTorch 60-Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- [OpenCV Tutorials](https://docs.opencv.org/)
- [MediaPipe documentation](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)

## Next milestone

Use the saved face crops as input to a pre-trained image classifier in a later project stage. Evaluate the detector's limitations before drawing conclusions from any predictions.
