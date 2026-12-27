# Deepfake Detector

Week 1: Foundations and Face Extraction

## Overview

This project builds a Deepfake Detection web app. Week 1 covers the foundation: a computer vision pipeline that takes a video or image, extracts frames, detects faces and saves cropped faces for later classification.

    Input Video -> Frame Extraction -> Face Detection -> Face Cropping -> Saved Face Images

## Libraries Used

| Library | Purpose |
|---|---|
| OpenCV | Reading images and videos, resizing, cropping, colour conversion, drawing boxes |
| NumPy | Array operations on images |
| PyTorch | Converting images to tensors |
| MediaPipe | Face detection (BlazeFace short-range model) |

## Project Structure

    Deepfake-Detector-TL/
    ├── src/
    │   ├── record_sample.py     # records a sample video/photo from the webcam
    │   ├── image_basics.py      # Task 3: image loading, conversion, resize, crop, tensor
    │   ├── video_frames.py      # Task 4: frame extraction from video
    │   └── extract_faces.py     # Task 5: full face detection + cropping pipeline
    ├── models/
    │   └── blaze_face_short_range.tflite
    ├── outputs/
    │   ├── image_basics/        # outputs of image_basics.py
    │   ├── faces/               # cropped face images
    │   └── screenshots/         # frames with bounding boxes drawn
    ├── requirements.txt
    └── README.md

## Setup

    git clone https://github.com/Shadcosmo/Deepfake-Detector-TL.git
    cd Deepfake-Detector-TL
    git checkout feature/26119033-Priyanshu-Raj
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    mkdir -p data outputs/frames outputs/faces outputs/screenshots outputs/image_basics

Download the face detection model if it is missing:

    curl -L -o models/blaze_face_short_range.tflite https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

Put your own `sample.mp4` and `sample.jpg` in `data/`, or record them with `python src/record_sample.py`. The `data/` folder is git-ignored.

## How to Run

    # Task 3: image basics
    python src/image_basics.py data/sample.jpg

    # Task 4: extract one frame per second from a video
    python src/video_frames.py data/sample.mp4 1

    # Task 5: full pipeline (video or image)
    python src/extract_faces.py data/sample.mp4 1
    python src/extract_faces.py data/sample.jpg

## Implementation Details

### Image processing (`image_basics.py`)
- Loads an image with OpenCV and prints its height, width, channels and dtype.
- Converts BGR to RGB, resizes to 224x224 and center-crops using NumPy slicing.
- Converts the image to a PyTorch tensor: shape (H, W, C) uint8 becomes (C, H, W) float in [0, 1], then normalises with ImageNet mean/std and adds a batch dimension (1, C, H, W).

### Video processing (`video_frames.py`)
- Opens a video with `cv2.VideoCapture`, reads FPS and frame count.
- Saves one frame every N seconds (fixed frame interval = FPS x N) to `outputs/frames/`.

### Face detection and cropping (`extract_faces.py`)
- Samples frames from a video (or takes a single image).
- Detects faces with the MediaPipe BlazeFace model.
- Draws bounding boxes (with confidence scores) and saves them to `outputs/screenshots/`.
- Crops each face with 20% padding (clamped to the image borders) and saves it to `outputs/faces/`.
- If no face is detected, the frame is skipped with a message and counted in the final summary.
- If multiple faces appear, each one is saved as a separate crop.

## Results

Sample data: a public-domain NASA astronaut portrait (bundled with scikit-image) and a 10-second video made from it with a slow zoom (1 frame/second sampled). Faces were detected and cropped in the video frames and in the single photo, and a blank image with no face was handled gracefully with a skip message. Personal webcam recordings are kept out of the repository for privacy.

## Run on Google Colab

Open `notebooks/Week1_Colab.ipynb` in Google Colab (File > Upload notebook). Run the cells in order: the notebook clones this repo, installs the libraries, lets you upload any video, then extracts frames, detects and crops faces, shows the results and offers a zip download. A free GPU can be enabled from Runtime > Change runtime type.

## Concepts Learned

**Images as pixels and tensors.** A digital image is a grid of pixels. A colour image is stored as a 3D array of shape H x W x 3 (height, width, channels), each value 0-255. PyTorch models expect a tensor of shape C x H x W with float values, usually scaled to [0, 1] and normalised, plus a batch dimension, so the model sees N x C x H x W.

**BGR vs RGB.** OpenCV loads and saves images in BGR order for historical reasons, while most libraries (MediaPipe, PyTorch models, matplotlib) expect RGB. Skipping the conversion swaps the red and blue channels and gives wrong colours, and can hurt model accuracy.

**CNNs.** A Convolutional Neural Network slides small learnable filters over the image. Early layers detect edges and textures, deeper layers detect parts like eyes or mouths. Pooling layers shrink the feature maps, and final fully connected layers turn the features into class probabilities (for example Real vs Fake).

**Vision Transformers (ViTs).** A ViT splits the image into fixed-size patches (such as 16x16), turns each patch into a vector (like a word token), and passes them through transformer self-attention layers. Attention lets every patch look at every other patch, so the model captures global relationships across the image. CNNs are strong with local patterns, and ViTs tend to do well with global context given enough data.

**Pre-trained models.** Models trained on huge datasets have already learned general visual features. Training from scratch needs a lot of data, compute and time. Reusing a pre-trained model (and optionally fine-tuning it) gives better results with far less effort, which is why Week 2 uses a pre-trained HuggingFace deepfake classifier.

## Sample Outputs

See `outputs/screenshots/` for frames with detected faces boxed, `outputs/faces/` for cropped faces, and `outputs/image_basics/` for the image processing results.

## Week 2: Pre-trained Model and Image Detection MVP

Pipeline:

    Input Image -> Face Detection -> Face Cropping -> Preprocessing -> Deepfake Classification -> Prediction and Confidence Scores

### Models used

| Model | Architecture | Input | Labels |
|---|---|---|---|
| `dima806/deepfake_vs_real_image_detection` (default) | ViT-base, patch 16 (fine-tuned from `google/vit-base-patch16-224-in21k`) | RGB 224x224 | Real, Fake |
| `prithivMLmods/Deep-Fake-Detector-v2-Model` (comparison) | ViT-base, patch 16 | RGB 224x224 | Realism, Deepfake |

Both are image classifiers that expect a face image and were fine-tuned from a general ViT on a "real vs fake" face dataset. According to the model card, `dima806` reports about 99% accuracy on its own test set, but it also warns that its training data is about 3 years old and that newer generators cause concept drift. I did not choose a model on accuracy claims alone. The results below show why.

### New files

- `src/face_detection.py`: the Week 1 MediaPipe detector, returning padded face crops. If the whole image has no face, it searches overlapping tiles (tiled fallback) so that small faces are enlarged, and merges overlapping boxes.
- `src/classifier.py`: loads a Hugging Face model, runs inference, returns Real/Fake probabilities and raw logits.
- `src/pipeline.py`: full pipeline (also a command-line tool).
- `src/compare_models.py`: runs all test images through both models and writes `outputs/week2/comparison.md`.
- `app.py`: Streamlit web app.

### How inference works

1. The model's image processor resizes the face crop to 224x224, scales pixels to [0, 1] and normalises them.
2. The ViT splits the image into 16x16 patches and outputs **logits**: one raw score per class (unbounded, not probabilities).
3. **Softmax** turns the logits into probabilities that sum to 1. These are the Real and Fake confidence scores.
4. The predicted label is the class with the higher probability.

This is **transfer learning**: the model starts from a ViT pre-trained on a large general image dataset, and only the final classification layers were fine-tuned for real-vs-fake. I did not train anything.

### Handling edge cases

- **No face detected:** the app shows a warning and does not classify.
- **Multiple faces:** each face is cropped and classified separately. The image is flagged "AI-Manipulated" if any face has Fake probability above 50%.
- **Invalid file:** the app shows an error message instead of crashing.
- **Phone photos:** EXIF rotation is corrected before detection.

### Run the app

    pip install -r requirements.txt
    python -m streamlit run app.py

The first run downloads the model (a few hundred MB). Command-line version:

    python src/pipeline.py path/to/image.jpg
    python src/pipeline.py path/to/image.jpg prithivMLmods/Deep-Fake-Detector-v2-Model
    python src/compare_models.py

### Test examples

Test images: a public-domain NASA astronaut portrait (`data/public_sample.jpg`, from scikit-image), 4 StyleGAN-generated faces from thispersondoesnotexist.com (`random-person*.jpeg`, included in `test_images/`), and 4 real photos from Wikimedia Commons (Creative Commons or public domain; not redistributed in this repository). One of the Wikimedia photos is a second NASA studio portrait.

| Image | Model | Face | Real % | Fake % | Prediction |
|---|---|---|---|---|---|
| public_sample.jpg | deepfake_vs_real_image_detection | #1 | 0.8 | 99.2 | Fake |
| not_an_image.jpg | deepfake_vs_real_image_detection | - | - | - | invalid file (UnidentifiedImageError) |
| random-person.jpeg | deepfake_vs_real_image_detection | #1 | 0.1 | 99.9 | Fake |
| random-person1.jpeg | deepfake_vs_real_image_detection | #1 | 94.8 | 5.2 | Real |
| random-person2.jpeg | deepfake_vs_real_image_detection | #1 | 0.6 | 99.4 | Fake |
| random-person3.jpeg | deepfake_vs_real_image_detection | #1 | 0.2 | 99.8 | Fake |
| real_wikimedia_1.jpg | deepfake_vs_real_image_detection | #1 | 1.4 | 98.6 | Fake |
| real_wikimedia_2.jpg | deepfake_vs_real_image_detection | #1 | 77.0 | 23.0 | Real |
| real_wikimedia_3.jpg | deepfake_vs_real_image_detection | #1 | 0.1 | 99.9 | Fake |
| real_wikimedia_4.jpg | deepfake_vs_real_image_detection | #1 | 3.2 | 96.8 | Fake |
| public_sample.jpg | Deep-Fake-Detector-v2-Model | #1 | 53.3 | 46.7 | Real |
| not_an_image.jpg | Deep-Fake-Detector-v2-Model | - | - | - | invalid file (UnidentifiedImageError) |
| random-person.jpeg | Deep-Fake-Detector-v2-Model | #1 | 64.7 | 35.3 | Real |
| random-person1.jpeg | Deep-Fake-Detector-v2-Model | #1 | 53.3 | 46.7 | Real |
| random-person2.jpeg | Deep-Fake-Detector-v2-Model | #1 | 53.8 | 46.2 | Real |
| random-person3.jpeg | Deep-Fake-Detector-v2-Model | #1 | 75.7 | 24.3 | Real |
| real_wikimedia_1.jpg | Deep-Fake-Detector-v2-Model | #1 | 81.2 | 18.8 | Real |
| real_wikimedia_2.jpg | Deep-Fake-Detector-v2-Model | #1 | 35.7 | 64.3 | Fake |
| real_wikimedia_3.jpg | Deep-Fake-Detector-v2-Model | #1 | 82.7 | 17.3 | Real |
| real_wikimedia_4.jpg | Deep-Fake-Detector-v2-Model | #1 | 42.5 | 57.5 | Fake |

### Observations (small sample, not an accuracy measurement)

| | `dima806` | `Deep-Fake-Detector-v2` |
|---|---|---|
| AI-generated faces flagged Fake | 3 of 4 | 0 of 4 |
| Real photos labelled Real | 1 of 5 | 3 of 5 |

- Neither model separated real and AI-generated images reliably on these 9 images. `dima806` leans toward "Fake" and v2 leans toward "Real". High confidence did not mean a correct prediction: `dima806` gave 96.8% to 99.9% Fake to four real photos, including both studio-style NASA portraits.
- `Deep-Fake-Detector-v2` scores stay close to 50/50 for most images, so it is mostly uncertain.
- Possible reasons (not tested): the training data is older than the generator that made these images; the models may respond to image style (studio lighting, film scans, compression) rather than real manipulation artifacts; and a small face crop upscaled to 224x224 loses detail.
- The four AI-generated images carry a visible "StyleGAN2 (Karras et al.)" label in a corner. The classifier only receives the face crop, which excludes that corner, but real-world fakes are not labelled like this.
- The tea-field and weaver photos contain small faces in large scenes. The whole-image detector found no face in them (the short-range BlazeFace model shrinks its input to about 128x128 pixels). They are found only by the tiled fallback described above, and the resulting crops are small, so their predictions are especially unreliable. The two models also disagree on the weaver.
- 9 test images cannot measure accuracy. Week 3 will test on a public benchmark subset.

### Limitations

- Image-only: no video yet (Week 3).
- Both models were trained to separate real faces from one kind of fake and may not generalise to other generators or face-swap deepfakes.
- A prediction is a probability from a pre-trained model, not proof that an image is real or fake.

### App screenshots\n\n(add screenshots)\n\n## Roadmap

- [x] Week 1: Foundations, frame extraction, face detection and cropping
- [x] Week 2: Pre-trained deepfake classifier and Streamlit app
- [ ] Week 3: Video analysis and model comparison
- [ ] Week 4: Polish, deploy and demo
