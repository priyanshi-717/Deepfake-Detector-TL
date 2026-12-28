# Deepfake Detector – Image & Video Analysis

A Python-based Deepfake Detection project that analyzes images and videos, detects and extracts human faces, and classifies the extracted faces as **Real** or **Fake** using a pretrained deep learning model.

The project combines OpenCV, MediaPipe, PyTorch, and Hugging Face Transformers to create an image and video processing pipeline for deepfake detection.

## Features

- Image loading and preprocessing.
- Video loading and frame extraction.
- Face detection using MediaPipe BlazeFace.
- Multiple face detection in a single image.
- Face extraction with configurable padding.
- Video frame sampling for efficient processing.
- Face extraction from sampled video frames.
- Saving extracted face crops as individual images.
- Deepfake classification using a pretrained DeiT model.
- Individual face predictions with Fake and Real scores.
- Overall analysis using majority voting and average prediction scores.

## Technologies Used

| Technology                | Purpose                                 |
| ------------------------- | --------------------------------------- |
| Python                    | Core programming language               |
| OpenCV                    | Image and video processing              |
| MediaPipe                 | Face detection                          |
| NumPy                     | Image array processing                  |
| PyTorch                   | Deep learning inference                 |
| Hugging Face Transformers | Pretrained model loading and processing |
| Pillow                    | Image conversion and handling           |
| Matplotlib                | Visualization during image analysis     |

## Project Structure

```text
Deepfake-Detector-TL/
│
├── models/
│   └── blaze_face_short_range.tflite
│
├── data/
│   └── test.jpg
│
├── outputs/
│   └── faces/
│       ├── face_1.jpg
│       ├── face_2.jpg
│       └── ...
│
├── Image_processing.py
├── video_processing.py
├── model.py
├── test.py
├── requirements.txt
└── .gitignore
```

## 1. Image Preprocessing and Face Extraction

Image preprocessing is implemented in `Image_processing.py`.

The image processing pipeline performs the following operations:

1. **Image Loading:** Loads the input image using OpenCV's `cv2.imread()`.
2. **Color Conversion:** Converts the image from BGR to RGB format.
3. **Face Detection:** Uses MediaPipe Tasks Face Detector with the BlazeFace Short Range model.
4. **Bounding Box Extraction:** Retrieves the coordinates of detected faces.
5. **Face Cropping:** Extracts individual face regions using the detected bounding boxes.
6. **Padding:** Supports configurable padding around the detected face regions.
7. **Output:** Returns the extracted face images and their corresponding bounding boxes.

### Face Detection Model

The project uses MediaPipe's BlazeFace Short Range model:

`blaze_face_short_range.tflite`

The model is stored in the `models/` directory and is used for detecting faces in images and video frames.

### Face Extraction Testing

Several experiments were conducted to examine the face detection and extraction pipeline.

#### Test 1: Multiple Face Detection

**Objective:** Verify whether the detector can identify multiple faces within a single image.

**Experiment:**

- An image containing multiple human faces was provided as input.
- MediaPipe detected the faces.
- Each detected face was extracted separately.

**Observed Result:**

- Total faces detected: 3
- Three individual face crops were generated.

| Extracted Face | Image Dimensions |
| -------------- | ---------------- |
| Face 1         | 873 × 873        |
| Face 2         | 873 × 873        |
| Face 3         | 997 × 997        |

**Conclusion:** The pipeline successfully detected and extracted multiple faces from a single image.

#### Test 2: Face Crop Padding

**Objective:** Examine the effect of padding on extracted face regions.

**Experiment:**

- The face extraction function was tested with a padding ratio of `0`.
- The extracted crops were examined.
- Different padding settings were considered to control the amount of surrounding area included in the crop.

**Conclusion:** Padding is configurable, allowing the extraction process to include additional surrounding regions when required.

#### Test 3: Video Frame Face Extraction

**Objective:** Verify face detection and extraction from video input.

**Experiment:**

- A video was loaded using OpenCV.
- Frames were extracted at a sampling interval of 30.
- Each sampled frame was converted to RGB.
- MediaPipe detected faces in each sampled frame.
- All detected faces were collected.

**Conclusion:** The video processing pipeline successfully reuses the image face detection function to extract faces from sampled video frames.

#### Test 4: Saving Extracted Face Images

**Objective:** Verify that extracted faces can be stored as individual image files.

**Experiment:**

- Each extracted face was converted from RGB to BGR.
- OpenCV's `cv2.imwrite()` was used to save the images.
- Each face was saved separately in the `outputs/faces/` directory.

**Output Structure:**

```text
outputs/
└── faces/
    ├── face_1.jpg
    ├── face_2.jpg
    └── face_3.jpg
```

**Conclusion:** Extracted face crops can be stored independently and used as inputs for the classification stage.

## 2. Video Preprocessing and Face Extraction

Video processing is implemented in `video_processing.py`.

The pipeline uses OpenCV to extract frames and MediaPipe to detect faces in those frames.

### Processing Steps

1. **Video Loading:** Opens the video using `cv2.VideoCapture()`.
2. **Video Information:** Retrieves the video's FPS and total frame count.
3. **Frame Sampling:** Extracts frames at a fixed interval instead of processing every frame.
4. **RGB Conversion:** Converts sampled frames from BGR to RGB.
5. **Face Detection:** Passes each sampled frame to the face detection function.
6. **Face Extraction:** Crops all detected faces and stores them in a collection.
7. **Output:** Returns all extracted face crops for further classification.

### Frame Sampling

The default sampling rate is:

```python
sample_rate = 30
```

This means every 30th frame is selected for processing.

Frame sampling helps reduce the number of frames that need to be analyzed.

## 3. Pretrained Deepfake Detection Model

The project uses the pretrained Hugging Face model:

**Model:** [`sakshamkr1/deitfake-v2`](https://huggingface.co/sakshamkr1/deitfake-v2)

The model is integrated through `model.py` using PyTorch and Hugging Face Transformers.

### Model Loading

The following components are loaded:

- `AutoImageProcessor` for image preprocessing.
- `AutoModelForImageClassification` for deepfake classification.

The model automatically selects the available device:

- CUDA GPU, if available.
- CPU, otherwise.

The model is also set to evaluation mode using:

```python
model.eval()
```

### Face Classification

Each extracted face is passed to the pretrained model.

The classification process involves:

1. Converting the extracted NumPy face array into a PIL image.
2. Processing the image using the pretrained image processor.
3. Passing the processed image through the model.
4. Applying Softmax to obtain class probabilities.
5. Identifying the predicted class.
6. Extracting Fake and Real prediction scores.

The model produces the following information for each face:

- Predicted label.
- Fake score.
- Real score.
- Prediction confidence.

## 4. Individual Face Predictions

Every extracted face is classified independently.

For each face, the program displays:

```text
========== FACE 1 ==========
Prediction: Real
Fake Score: XX.XX %
Real Score: XX.XX %
```

The scores represent the model's predicted class probabilities, not guaranteed accuracy.

## 5. Overall Analysis

After classifying all extracted faces, the project performs an overall analysis using the functions in `model.py`.

Two approaches are used:

### Majority Voting

The program counts the number of faces classified as Real and Fake.

- If Fake predictions are greater, the overall prediction is Fake.
- If Real predictions are greater, the overall prediction is Real.
- If both counts are equal, the result is Inconclusive.

### Average Prediction

The program calculates the average Fake and Real scores across all extracted faces.

The average Fake score is used to determine the average prediction:

- Average Fake score greater than 50% → Fake.
- Average Fake score lower than 50% → Real.
- Average Fake score equal to 50% → Inconclusive.

The final output includes:

- Total faces classified.
- Number of Real faces.
- Number of Fake faces.
- Majority prediction.
- Average prediction.
- Average Fake score.
- Average Real score.

## 6. Running the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/Slizzzzzzzzzz/Deepfake-Detector-TL.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Deepfake-Detector-TL
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Provide an Input File

Place your image or video inside the `data/` directory.

Update the `input_path` variable in `test.py`.

For an image:

```python
input_path = "data/test.jpg"
```

For a video:

```python
input_path = "data/test.mp4"
```

### Step 6: Run the Project

```bash
python test.py
```

The program will:

1. Identify the input type.
2. Detect and extract faces.
3. Save cropped face images inside `outputs/faces/`.
4. Load the pretrained model.
5. Classify each extracted face.
6. Display individual predictions.
7. Generate the overall analysis.

## 7. Output

The project produces two main types of output:

**1. Cropped Face Images**

Saved inside:

```text
outputs/faces/
```

**2. Terminal Predictions**

Displays individual face classifications and the final overall analysis.

## Author

**Saksham Gupta**

GitHub: [@Slizzzzzzzzzz](https://github.com/Slizzzzzzzzzz)

---

*This project demonstrates an image and video preprocessing pipeline combined with pretrained deep learning inference for deepfake detection.*


## Sample Outputs

### 1. Face Detection

The following image demonstrates face detection using MediaPipe. Four faces were detected successfully.

![Face Detection](screenshots/face_detection.png)

### 2. Extracted Faces

The detected faces are cropped and saved individually for further processing.

| Face 1 | Face 2 |
|---|---|
| ![Face 1](screenshots/face_1.jpg) | ![Face 2](screenshots/face_2.jpg) |

| Face 3 | Face 4 |
|---|---|
| ![Face 3](screenshots/face_3.jpg) | ![Face 4](screenshots/face_4.jpg) |

### 3. Classification Output

The four extracted faces were passed through the pretrained deepfake detection model. All four were classified as Fake in this particular test.

*Note: These are model predictions, not verified ground-truth labels or accuracy measurements.*
