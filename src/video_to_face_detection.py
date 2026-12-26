import os, shutil, urllib.request
import cv2 as cv
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision


data_directory = "data"               #paths to the video file
video_path = "sample.mp4"
frame_interval = 3                 # a natural number which indicates the time period(>1) of extracting frames
frames_directory = "extracted_frames"     #seperate directory for extracted frames
faces_directory = "detected_faces"
MODEL_PATH = "models/blaze_face_short_range.tflite"                             #mediapipe model path
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
             "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
options = vision.FaceDetectorOptions(                               #configuring model
    base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.5,
)
def load_detector():
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)   #downloading model file
    return vision.FaceDetector.create_from_options(options)         #creating face detector


def detect_faces(bgr,detector):                                              #detector function
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)        #converting, as open cv operates in bgr
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb) #creating mediapipe object
    return detector.detect(mp_img).detections


def crop_face(bgr, det, margin=0.18):        #crop function, take image, result of faces one by one
    h, w = bgr.shape[:2]                    #margin is defined so that box covers whole face, because generally it extends from forhead to chin
    bb = det.bounding_box
    mx, my = int(bb.width * margin), int(bb.height * margin)
    x1 = max(bb.origin_x - mx, 0)           #max and min functions are applied so that the crop box does not go out of image
    y1 = max(bb.origin_y - my, 0)
    x2 = min(bb.origin_x + bb.width + mx, w)
    y2 = min(bb.origin_y + bb.height + my, h)
    return bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def clear_directory(directory):
    #deletes old files and recreates the empty directory, so results of a previous video never mix with the new one
    shutil.rmtree(directory, ignore_errors=True)
    os.makedirs(directory, exist_ok=True)


def extract_frames(data_directory, video_path, frames_directory, frame_interval):
    #extracting frames
    cnt=0
    saved=0
    cap = cv.VideoCapture(os.path.join(data_directory, video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0     #reading fps from video
    step = max(int(frame_interval*fps),1)       #no of frames skipped in between extractions
    clear_directory(frames_directory)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:                     #covering case where there is no frame returned
            print("Can't receive frame (stream end?). Exiting ...")
            break
        if cnt%step==0 :
            filename = os.path.join(frames_directory,f"frame_{int(cnt/step):04d}.png")   #png is lossless, no compression artifacts
            cv.imwrite(filename,frame)
            saved+=1
        cnt+=1
    cap.release()
    print(f"Extracted {saved} frames to '{frames_directory}/'.")
    return saved


def process_video(frames_directory, faces_directory):
    #full face detection and cropping flow
    
    detector = load_detector()         #creating face detector

    clear_directory(faces_directory)
    no_face = []
    for frame in sorted(os.listdir(frames_directory)):
        img = cv.imread(os.path.join(frames_directory, frame))
        if img is None:
            continue
        dets = detect_faces(img,detector)
        if not dets:
            no_face.append(frame)       #list of images with negative detection
            continue
        numf = len(dets)
        for det in dets:
            face,(x1,y1,x2,y2)= crop_face(img,det)
            if face.size == 0:
                continue
            img_no = os.path.splitext(frame)[0]
            cv.imwrite(os.path.join(faces_directory,f"{img_no}_face_{numf}.png" ),face)
            numf= numf-1
    detector.close()
    print("frames with no face:", no_face)
    return no_face


def main():
    extract_frames(data_directory, video_path, frames_directory, frame_interval)
    process_video(frames_directory, faces_directory)


if __name__ == "__main__":
    main()