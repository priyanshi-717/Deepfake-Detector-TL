import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

matrices = {
    "Mean": [
        [46, 5, 2],
        [42, 9, 2]
    ],

    "Maximum": [
        [39, 12, 2],
        [29, 22, 2]
    ],

    "Top 3 Average": [
        [42, 9, 2],
        [37, 14, 2]
    ]
}

output_dir = Path("evaluation_plots")
output_dir.mkdir(exist_ok=True)

for method, values in matrices.items():

    matrix = np.array(values)

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(
        matrix,
        cmap="Blues",
        vmin=0,
        vmax=53
    )

    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(
        ["Realism", "Deepfake", "Inconclusive"]
    )

    ax.set_yticklabels(
        ["Realism", "Deepfake"]
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_title(f"Confusion Matrix - {method}")

    for i in range(2):

        for j in range(3):

            ax.text(
                j, i, matrix[i, j],
                ha="center",
                va="center",
                fontsize=18,
                color="white" if matrix[i, j] > 26 else "black"
            )

    fig.colorbar(image)

    plt.tight_layout()

    filename = method.lower().replace(" ", "_")

    plt.savefig(
        output_dir / f"confusion_{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved confusion matrix: {method}")

print("\nAll confusion matrices generated successfully!")
# Aggregation performance comparison

methods = ["Mean", "Maximum", "Top 3 Average"]

accuracy = [51.89, 57.55, 52.83]
precision = [64.29, 64.71, 60.87]
recall = [16.98, 41.51, 26.42]
f1_score = [26.87, 50.57, 36.84]

x = np.arange(len(methods))

width = 0.2

fig, ax = plt.subplots(figsize=(11, 6))

bars1 = ax.bar(
    x - 1.5 * width, accuracy, width,
    label="Accuracy"
)

bars2 = ax.bar(
    x - 0.5 * width, precision, width,
    label="Precision"
)

bars3 = ax.bar(
    x + 0.5 * width, recall, width,
    label="Recall"
)

bars4 = ax.bar(
    x + 1.5 * width, f1_score, width,
    label="F1-score"
)

ax.set_title("Performance Comparison of Aggregation Strategies")

ax.set_ylabel("Performance (%)")

ax.set_xticks(x)
ax.set_xticklabels(methods)

ax.set_ylim(0, 100)

ax.legend()

ax.grid(axis="y", alpha=0.2)

for bars in [bars1, bars2, bars3, bars4]:

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=9
    )

plt.tight_layout()

plt.savefig(
    output_dir / "aggregation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Aggregation comparison graph saved successfully!")
# Pretrained model performance comparison

metrics = ["Accuracy", "Precision", "Recall", "F1-score"]

model1 = [51.89, 64.29, 16.98, 26.87]
model2 = [50.00, 100.00, 3.77, 7.27]

x = np.arange(len(metrics))

width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2,
    model1,
    width,
    label="Model 1 - prithivMLmods ViT"
)

bars2 = ax.bar(
    x + width / 2,
    model2,
    width,
    label="Model 2 - hamzenium ViT"
)

ax.set_title("Pretrained Deepfake Classifier Comparison")

ax.set_ylabel("Performance (%)")

ax.set_xticks(x)
ax.set_xticklabels(metrics)

ax.set_ylim(0, 110)

ax.legend()

ax.grid(axis="y", alpha=0.2)

for bars in [bars1, bars2]:

    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=3,
        fontsize=10
    )

plt.tight_layout()

plt.savefig(
    output_dir / "model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("Model comparison graph saved successfully!")