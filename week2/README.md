# Deepfake Detection — Week 2: Pre-trained Detector MVP

## Objective

Build a working image deepfake detection web application using a pre-trained classifier from Hugging Face and the MediaPipe face extraction pipeline developed in Week 1. The application runs inference without training a new model.

## Features

- Upload JPG, JPEG and PNG images through a Streamlit interface.
- Automatically detect and crop human faces using MediaPipe BlazeFace.
- Analyse the original image and each detected face using a pre-trained Vision Transformer (ViT).
- Display Realism and Deepfake scores, predicted labels and model confidence.
- Flag disagreements between full-image and face-level predictions as inconclusive.
- Handle images without detectable faces and invalid or corrupted image files.
- Cache the loaded classifier in memory to avoid repeated initialization.

## Pipeline

```text
Upload image -> Validate and preview -> MediaPipe face detection
                                          |
                                 No faces? Show warning
                                          |
                                    Faces detected
                                    /             \
                            Original image      Cropped faces
                                    \             /
                                 ViT classification
                                          |
                               Softmax + label mapping
                                          |
                         Display scores and compare predictions
```

The classifier preprocesses RGB images to 224 x 224 pixels. It produces two logits, which are converted into scores using Softmax. The output class mapping is read from the model configuration: `0 = Realism`, `1 = Deepfake`. A disagreement between the two input types is reported rather than combined into a single unvalidated score.

## Project files

| File | Responsibility |
| --- | --- |
| `app.py` | Streamlit interface and pipeline integration |
| `face_detector.py` | MediaPipe detector creation and face cropping |
| `classifier.py` | Cached model loading, preprocessing and inference |
| `blaze_face_short_range.tflite` | Required face detector asset; download if absent |
| `requirements.txt` | Direct Python dependencies |
| `.gitignore` | Excludes virtual environments, caches and other generated files |
| `README.md` | Setup, implementation and testing documentation |

## Setup and execution

The working prototype was tested on Windows with Python 3.13.5 and CPU-only PyTorch. Run these commands in Command Prompt from the directory containing `app.py`.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

If `blaze_face_short_range.tflite` is not already present beside `face_detector.py`, download it from the model repository:

```bat
hf download litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range blaze_face_short_range.tflite --local-dir .
```

Launch the app:

```bat
python -m streamlit run app.py
```

Open `http://localhost:8501` in a browser. Upload an image and select **Detect Deepfake**. An internet connection is required for the initial download of the Hugging Face classifier weights. The weights are cached locally and are not included in the repository.

The installed development environment passed `pip check`. The simplified requirements file and these setup instructions have not yet been independently tested in a fresh environment.

## Model and tools

- Face detection: MediaPipe Tasks API and BlazeFace short-range model.
- Classification: `prithivMLmods/Deep-Fake-Detector-v2-Model` (Vision Transformer), loaded with Hugging Face Transformers and PyTorch.
- Image handling: OpenCV, Pillow and NumPy.
- Interface: Streamlit.

## Preliminary experiments

The following scores were observed during manual testing of three images. Ground-truth labels are based on the developer's identification of the two synthetic images and the assumption that the first photograph is genuine.

| Test image | Expected label | Cropped-face fake score | Full-image fake score | Result |
| --- | --- | ---: | ---: | --- |
| Photograph | Realism | 12.62% | 70.20% | Disagreement |
| AI-generated image 1 | Deepfake | 38.72% | 71.91% | Disagreement |
| AI-generated image 2 | Deepfake | 40.55% | 73.92% | Disagreement |

The cropped-face method classified one of these three samples correctly, while the full-image method classified two correctly, under the assumed labels. These observations motivated the dual-analysis interface. They do not establish overall model accuracy or demonstrate that dual analysis improves accuracy.

### Functional testing

| Test | Observed outcome |
| --- | --- |
| Image upload, preview and inference | Completed successfully |
| Full-image and cropped-face analysis | Scores displayed separately |
| Conflicting predictions | Inconclusive warning displayed |
| Multiple faces | Independent face analysis worked, as confirmed during manual testing |
| Image without a face | No-face warning displayed |
| Blurry image | No face detected; application continued without crashing |
| Corrupted JPG | Invalid-image error displayed without a traceback |

## Limitations

- The classifier can produce false positives and false negatives, even with high confidence.
- Cropping and resizing can change the model's predictions. The cause of the observed differences has not been established.
- Small, blurry or sideways faces may not be detected.
- Full-image and face-level scores are not independent evidence; both come from the same model.
- Softmax scores are not calibrated probabilities of authenticity. Agreement does not prove that an image is real or fake.
- Testing so far is exploratory, not a formal benchmark evaluation. This MVP should not be used as definitive evidence of manipulation.

## Next milestones

**Week 3:** Sample frames from short videos, detect and classify faces, aggregate predictions over time, compare models and evaluate on a labelled public benchmark subset using accuracy and confusion matrices.

**Week 4:** Polish the interface, deploy the application, finalize documentation and record a two-minute demonstration.

## Model credits

- [Deep-Fake-Detector-v2-Model by prithivMLmods](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) — model card lists Apache-2.0.
- [MediaPipe BlazeFace short-range model](https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range) — model card lists Apache-2.0.

The pre-trained models are third-party assets. Their respective license and attribution requirements apply; this project does not claim ownership of their weights.
