import os, json
import cv2 as cv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                          #so that plots can be saved without opening a window
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_auc_score
from video_to_face_detection import load_detector, detect_faces, crop_face


subset_csv = os.path.join("data", "ff_c23", "subset.csv")       #list of the videos with labels, made by download_subset.py
results_directory = "results"
frame_interval = 3                 #seconds between the frames that are taken from a video


def sample_frames(video_path,frame_interval=1.0):
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    fps = cap.get(cv.CAP_PROP_FPS) or 30.0
    step = max(int(frame_interval*fps),1)
    cnt = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if cnt%step == 0:
            yield frame
        cnt += 1
    cap.release()


def score_video(video_path, detector, score_fn, min_face=80,frame_interval=1.0):     #score_fn takes a face and gives probability of fake
    scores = []
    n_sampled = 0
    for frame in sample_frames(video_path,frame_interval):
        n_sampled += 1
        dets = detect_faces(frame, detector)
        if not dets:
            continue
        det = max(dets, key=lambda d: d.bounding_box.width*d.bounding_box.height)      #taking the biggest face if there are many
        face, box = crop_face(frame, det)
        if min(face.shape[:2]) < min_face:        #very small faces are not reliable, so skipping them
            continue
        scores.append(float(score_fn(face)))
    return scores, n_sampled


def evaluate_subset(detector, score_fn, min_frames=3):
    subset = pd.read_csv(subset_csv, dtype={"pair_id": str})
    frame_rows = []
    video_rows = []
    for i, row in subset.iterrows():
        scores, n_sampled = score_video(row["path"], detector, score_fn)
        for s in scores:
            frame_rows.append({"path": row["path"], "p_fake": s})
        enough = len(scores) >= min_frames          #videos with too few usable frames are left unscored
        video_rows.append({"path": row["path"], "label": int(row["label"]), "pair_id": row["pair_id"],
                           "frames_sampled": n_sampled, "frames_used": len(scores),
                           "video_score": np.mean(scores) if enough else None,
                           "frame_std": np.std(scores) if scores else None})
        print(os.path.basename(row["path"]), len(scores), "/", n_sampled, "frames used")
    return pd.DataFrame(frame_rows), pd.DataFrame(video_rows)


def compute_metrics(video_df, threshold=0.5):
    d = video_df.dropna(subset=["video_score"])        #fake is the positive class
    y_true = d["label"].astype(int)
    y_pred = (d["video_score"] > threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision = tp/(tp+fp) if tp+fp else 0
    recall = tp/(tp+fn) if tp+fn else 0
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
    return {"n_videos": len(video_df), "n_scored": len(d), "threshold": threshold,
            "confusion_matrix": cm.tolist(), "accuracy": float((tp+tn)/len(d)),
            "precision": float(precision), "recall": float(recall), "f1": float(f1),
            "roc_auc": float(roc_auc_score(y_true, d["video_score"]))}


def paired_comparison(video_df):          #in how many pairs the fake video got a higher score than its real one
    d = video_df.dropna(subset=["video_score"])
    real = d[d["label"] == 0].set_index("pair_id")["video_score"]
    fake = d[d["label"] == 1].set_index("pair_id")["video_score"]
    both = pd.concat([real, fake], axis=1, keys=["real", "fake"]).dropna()
    return {"n_pairs": len(both), "fake_scored_higher": int((both["fake"] > both["real"]).sum())}


def plot_confusion_matrix(cm, title, path):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(np.array(cm), display_labels=["Real", "Fake"]).plot(ax=ax, colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    from image_classifier import classify ,make_scorer       #imported here so that importing this file does not load the model
    detector = load_detector()
    m2 = make_scorer("prithivMLmods/Deep-Fake-Detector-v2-Model", "Deepfake")
    scorers = {"hamzenium": lambda face: classify(face)["fake"],
               "prithiv_v2": lambda face: m2(face)
               }      #second model will be added here
    os.makedirs(results_directory, exist_ok=True)
    for name, score_fn in scorers.items():
        frame_df, video_df = evaluate_subset(detector, score_fn)
        metrics = compute_metrics(video_df)
        metrics["pairs"] = paired_comparison(video_df)
        frame_df.to_csv(os.path.join(results_directory, f"frame_scores_{name}.csv"), index=False)
        video_df.to_csv(os.path.join(results_directory, f"video_scores_{name}.csv"), index=False)
        with open(os.path.join(results_directory, f"metrics_{name}.json"), "w") as f:
            json.dump(metrics, f, indent=2)
        plot_confusion_matrix(metrics["confusion_matrix"], f"Confusion matrix: {name}",
                              os.path.join(results_directory, f"confusion_matrix_{name}.png"))
        print(name, metrics)
    detector.close()


if __name__ == "__main__":
    main()