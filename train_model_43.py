"""Reconstructed training code for the deployed 4:3 experiment.
Adapted from the original 4:2:1 Colab export; not rerun or verified
against the deployed checkpoint. Run in a separate Colab workspace.
"""

import kagglehub
import os
from PIL import Image

path = kagglehub.dataset_download(
    "debajyatidey/faceforensics-videos-cropped-faces"
)

import tensorflow as tf
import numpy as np

print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

import os
import pandas as pd
from PIL import Image

records = []

for label in ["real", "fake"]:

    label_path = os.path.join(path, label)

    for video in os.listdir(label_path):

        video_path = os.path.join(label_path, video)

        for filename in os.listdir(video_path):

            img_path = os.path.join(video_path, filename)

            try:
                with Image.open(img_path) as img:
                    width, height = img.size

                    if width >= 115 and height >= 115:
                        records.append({
                            "image_path": img_path,
                            "label": label,
                            "video_id": video,
                            "width": width,
                            "height": height
                        })

            except Exception:
                continue

# Convert records into a DataFrame
df = pd.DataFrame(records)

from sklearn.model_selection import train_test_split

df["video_key"] = df["label"] + "_" + df["video_id"]

videos_df = df[["video_key", "label"]].drop_duplicates()

train_videos, temp_videos = train_test_split(
    videos_df,
    test_size=0.30,
    stratify=videos_df["label"],
    random_state=42
)

val_videos, test_videos = train_test_split(
    temp_videos,
    test_size=0.50,
    stratify=temp_videos["label"],
    random_state=42
)

train_df = df[df["video_key"].isin(train_videos["video_key"])].copy()

val_df = df[df["video_key"].isin(val_videos["video_key"])].copy()

test_df = df[df["video_key"].isin(test_videos["video_key"])].copy()

for name, split_df in [
    ("TRAIN", train_df),
    ("VALIDATION", val_df),
    ("TEST", test_df)
]:
    print(f"\n{name}")
    print("Images:", len(split_df))
    print("Videos:", split_df["video_key"].nunique())
    print(split_df["label"].value_counts())


# Check video-level leakage
print("\nVideo overlap checks:")

print(
    "Train-Val:",
    len(set(train_df["video_key"]) & set(val_df["video_key"]))
)

print(
    "Train-Test:",
    len(set(train_df["video_key"]) & set(test_df["video_key"]))
)

print(
    "Val-Test:",
    len(set(val_df["video_key"]) & set(test_df["video_key"]))
)

import tensorflow as tf
IMG_SIZE = 224
BATCH_SIZE = 32

label_map = {
    "fake": 1,
    "real": 0
}

def create_dataset(dataframe, training=False):

    image_paths = dataframe["image_path"].values

    labels = dataframe["label"].map(label_map).values.astype("float32")

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=42,
            reshuffle_each_iteration=True
        )

    def load_image(image_path, label):

        image = tf.io.read_file(image_path)

        image = tf.io.decode_image(
            image,
            channels=3,
            expand_animations=False
        )

        image.set_shape([None, None, 3])

        image = tf.image.resize_with_pad(
            image,
            IMG_SIZE,
            IMG_SIZE,
            antialias=False
        )

        image = tf.cast(image, tf.float32)

        return image, label

    dataset = dataset.map(
        load_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


train_ds = create_dataset(train_df, training=True)
val_ds = create_dataset(val_df)
test_ds = create_dataset(test_df)

print("TensorFlow datasets created successfully!")

class CombinedMetricCallback(tf.keras.callbacks.Callback):

    def on_epoch_end(self, epoch, logs=None):

        logs = logs or {}

        recall = logs.get("val_recall")
        auc = logs.get("val_auc")

        if recall is not None and auc is not None:

            score = (
                4 * recall +
                3 * auc
            ) / 7

            logs["val_combined_score"] = score

            print(f" - val_combined_score: {score:.4f}")

callbacks_stage1 = [
    CombinedMetricCallback(),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_combined_score",
        patience=5,
        mode="max",
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "stage1_best_model_43.keras",
        monitor="val_combined_score",
        mode="max",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=3,
        min_lr=1e-6
    )
]

callbacks_stage2 = [
    CombinedMetricCallback(),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_combined_score",
        patience=3,
        mode="max",
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "stage2_best_model_43.keras",
        monitor="val_combined_score",
        mode="max",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=1e-7
    )
]

from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB0

import tensorflow as tf

from tensorflow.keras.applications import EfficientNetB0

# Load pretrained EfficientNetB0
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze the entire backbone
base_model.trainable = False


# Build classification head
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(224, 224, 3)),

    base_model,

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(64, activation="relu"),

    tf.keras.layers.Dropout(0.5),

    tf.keras.layers.Dense(16, activation="relu"),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.summary()

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

history_stage1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks_stage1
)

# Unfreeze EfficientNetB0
base_model.trainable = True

# Keep Batch Normalization layers frozen
for layer in base_model.layers:

    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False


print("Total layers:", len(base_model.layers))

print(
    "Trainable layers:",
    sum(layer.trainable for layer in base_model.layers)
)

model.compile(

    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.0001
    ),

    loss="binary_crossentropy",

    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
        tf.keras.metrics.AUC(name="auc")
    ]
)

history_stage2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10,
    callbacks=callbacks_stage2
)

import os
import json
import shutil
import zipfile
import pickle
import pandas as pd
from google.colab import files

# ==========================================
# 1. CREATE BACKUP DIRECTORY
# ==========================================

backup_dir = "/content/Deepfake_Project_Backup"
os.makedirs(backup_dir, exist_ok=True)


# ==========================================
# 2. SAVE BEST MODEL CHECKPOINTS
# ==========================================

shutil.copy(
    "stage1_best_model_43.keras",
    os.path.join(backup_dir, "stage1_best_model_43.keras")
)

shutil.copy(
    "stage2_best_model_43.keras",
    os.path.join(backup_dir, "stage2_best_model_43.keras")
)


# ==========================================
# 3. SAVE DATASET SPLITS
# ==========================================

train_df.to_csv(
    os.path.join(backup_dir, "train_split.csv"),
    index=False
)

val_df.to_csv(
    os.path.join(backup_dir, "validation_split.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(backup_dir, "test_split.csv"),
    index=False
)


# ==========================================
# 4. SAVE FILTERED DATASET METADATA
# ==========================================

df.to_csv(
    os.path.join(backup_dir, "filtered_dataset_metadata.csv"),
    index=False
)


# ==========================================
# 5. SAVE TRAINING HISTORIES
# ==========================================

with open(
    os.path.join(backup_dir, "training_history.pkl"), "wb"
) as f:

    pickle.dump(
        {
            "stage1": history_stage1.history,
            "stage2": history_stage2.history
        },
        f
    )


# Save histories separately as CSV

pd.DataFrame(history_stage1.history).to_csv(
    os.path.join(backup_dir, "stage1_history.csv"),
    index=False
)

pd.DataFrame(history_stage2.history).to_csv(
    os.path.join(backup_dir, "stage2_history.csv"),
    index=False
)


# ==========================================
# 6. SAVE MODEL CONFIGURATION
# ==========================================

config = {

    "project": "Deepfake Detection System",

    "dataset": "debajyatidey/faceforensics-videos-cropped-faces",

    "architecture": "EfficientNetB0",

    "pretrained_weights": "ImageNet",

    "input_shape": [224, 224, 3],

    "label_mapping": {
        "fake": 1,
        "real": 0
    },

    "minimum_image_width": 115,

    "minimum_image_height": 115,

    "batch_size": BATCH_SIZE,

    "optimizer": "Adam",

    "loss": "binary_crossentropy",

    "stage1": {
        "learning_rate": 0.001,
        "backbone_trainable": False,
        "epochs_requested": 10,
        "early_stopping_patience": 5,
        "reduce_lr_patience": 3,
        "reduce_lr_factor": 0.2,
        "minimum_learning_rate": 1e-6
    },

    "stage2": {
        "learning_rate": 0.0001,
        "backbone_trainable": True,
        "batch_normalization_trainable": False,
        "epochs_requested": 10,
        "early_stopping_patience": 3,
        "reduce_lr_patience": 2,
        "reduce_lr_factor": 0.2,
        "minimum_learning_rate": 1e-7
    },

    "preprocessing": {
        "color_format": "RGB",
        "resize_method": "resize_with_pad",
        "target_size": [224, 224],
        "dtype": "float32",
        "antialias": False,
        "normalization": "EfficientNet internal rescaling"
    },

    "selection_metric": (
        "(4 * val_recall + 3 * val_auc) / 7"
    ),

    "metric_priorities": {
        "fake_recall": 4,
        "auc": 3
    }
}


with open(
    os.path.join(backup_dir, "config.json"), "w"
) as f:

    json.dump(config, f, indent=4)


# ==========================================
# 7. SAVE MODEL ARCHITECTURE
# ==========================================

with open(
    os.path.join(backup_dir, "model_summary.txt"), "w"
) as f:

    model.summary(
        print_fn=lambda x: f.write(x + "\n")
    )


# ==========================================
# 8. SAVE CALLBACK CONFIGURATION
# ==========================================

callback_info = {

    "stage1": {
        "early_stopping": {
            "monitor": "val_combined_score",
            "patience": 5,
            "mode": "max",
            "restore_best_weights": True
        },

        "reduce_lr": {
            "monitor": "val_loss",
            "factor": 0.2,
            "patience": 3,
            "min_lr": 1e-6
        },

        "checkpoint": "stage1_best_model_43.keras"
    },

    "stage2": {
        "early_stopping": {
            "monitor": "val_combined_score",
            "patience": 3,
            "mode": "max",
            "restore_best_weights": True
        },

        "reduce_lr": {
            "monitor": "val_loss",
            "factor": 0.2,
            "patience": 2,
            "min_lr": 1e-7
        },

        "checkpoint": "stage2_best_model_43.keras"
    }
}


with open(
    os.path.join(backup_dir, "callbacks.json"), "w"
) as f:

    json.dump(callback_info, f, indent=4)


# ==========================================
# 9. SAVE DATASET SUMMARY
# ==========================================

split_summary = {

    "train": {
        "images": len(train_df),
        "videos": train_df["video_key"].nunique(),
        "labels": train_df["label"].value_counts().to_dict()
    },

    "validation": {
        "images": len(val_df),
        "videos": val_df["video_key"].nunique(),
        "labels": val_df["label"].value_counts().to_dict()
    },

    "test": {
        "images": len(test_df),
        "videos": test_df["video_key"].nunique(),
        "labels": test_df["label"].value_counts().to_dict()
    }
}


with open(
    os.path.join(backup_dir, "dataset_summary.json"), "w"
) as f:

    json.dump(split_summary, f, indent=4)


# ==========================================
# 10. CREATE ZIP ARCHIVE
# ==========================================

zip_path = "/content/Deepfake_Project_Backup.zip"

if os.path.exists(zip_path):
    os.remove(zip_path)

with zipfile.ZipFile(
    zip_path, "w", zipfile.ZIP_DEFLATED
) as zipf:

    for root, dirs, filenames in os.walk(backup_dir):

        for filename in filenames:

            file_path = os.path.join(root, filename)

            arcname = os.path.relpath(
                file_path, backup_dir
            )

            zipf.write(file_path, arcname)


# ==========================================
# 11. VERIFY BACKUP
# ==========================================

with zipfile.ZipFile(zip_path, "r") as zipf:

    bad_file = zipf.testzip()

    saved_files = zipf.namelist()

if bad_file is None:

    print("BACKUP VERIFIED SUCCESSFULLY")

    print("\nFiles included:")

    for filename in saved_files:
        print("-", filename)

    print("\nTotal files:", len(saved_files))

    print(
        "\nZIP size:",
        round(os.path.getsize(zip_path) / (1024**2), 2),
        "MB"
    )

    # Download to local computer
    files.download(zip_path)

else:

    print("BACKUP VERIFICATION FAILED:", bad_file)





import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

# Load best Stage 2 model
best_model = tf.keras.models.load_model(
    "stage2_best_model_43.keras"
)

# Predict probabilities
y_prob = best_model.predict(test_ds)

# Convert probabilities into class predictions
# Fake = 1, Real = 0
y_pred = (y_prob.ravel() >= 0.5).astype(int)

# Extract actual labels from test dataset
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
]).astype(int)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Real", "Fake"],
    yticklabels=["Real", "Fake"]
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - EfficientNetB0")

plt.show()

print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Real", "Fake"],
        digits=4
    )
)