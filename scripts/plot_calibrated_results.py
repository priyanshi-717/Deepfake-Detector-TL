import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from src.detector_config import BINARY_CUTOFF, ensemble_fake_prob

os.makedirs("results", exist_ok=True)
pred_df = pd.read_csv("results/benchmark_predictions.csv")
comp_df = pd.read_csv("results/comparison.csv")

# 1) Add corrected vit-v2 and calibrated 3M logit probabilities
pred_df["prob_vit_v2_corrected"] = 1.0 - pred_df["prob_vit_v2"]
pred_df["prob_3m_calibrated"] = pred_df.apply(
    lambda r: ensemble_fake_prob({
        "tamarillo-small": r["prob_tamarillo_small"],
        "siglip2": r["prob_siglip2"],
        "vit-v2": r["prob_vit_v2"],
    }),
    axis=1,
)

# 2) Confusion Matrices on combined JPEG Q65 split (400 images: 200 face + 200 modern)
jpg = pred_df[pred_df["condition"] == "jpeg_q65"]
panels = [
    ("tamarillo-small", "prob_tamarillo_small", 0.50),
    ("siglip2", "prob_siglip2", 0.50),
    ("vit-v2 (Raw — Bug)", "prob_vit_v2", 0.50),
    ("vit-v2 (Corrected)", "prob_vit_v2_corrected", 0.50),
    ("vit-dima (Excluded)", "prob_vit_dima", 0.50),
    ("Calibrated 3M Logit", "prob_3m_calibrated", BINARY_CUTOFF),
]

fig, axes = plt.subplots(2, 3, figsize=(14, 8.5), dpi=200)
for ax, (title, col, thr) in zip(axes.flat, panels):
    y_pred = (jpg[col] >= thr).astype(int)
    cm = confusion_matrix(jpg["y_true"], y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Pred Real", "Pred Fake"], yticklabels=["True Real", "True Fake"],
    )
    ax.set_title(title, fontsize=11, fontweight="bold")
fig.suptitle("Combined JPEG Q65 Confusion Matrices (Legacy Deepfake + Modern AI, n=400)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("results/confusion_matrices_calibrated.png", dpi=200)
plt.close()

# 3) Robustness Comparison Bar Chart (Macro-F1 & FPR: Clean vs JPEG Q65)
keep = ["tamarillo-small", "siglip2", "vit-v2", "vit-v2 corrected", "50/50", "3M logit"]
agg = (
    comp_df[comp_df["model"].isin(keep)]
    .groupby(["model", "condition"], as_index=False)[["macro_f1", "fpr"]]
    .mean()
)
agg["model"] = pd.Categorical(agg["model"], categories=keep, ordered=True)
agg = agg.sort_values("model")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)
sns.barplot(data=agg, x="model", y="macro_f1", hue="condition", ax=ax1, palette="viridis")
ax1.set_title("Mean Macro-F1 Across Both Suites (Higher is Better)", fontweight="bold")
ax1.set_ylim(0, 1.05)
ax1.tick_params(axis="x", rotation=25)

sns.barplot(data=agg, x="model", y="fpr", hue="condition", ax=ax2, palette="rocket")
ax2.axhline(0.05, color="red", linestyle="--", linewidth=1.2, label="5% FPR Ceiling")
ax2.set_title("Mean False Positive Rate (Lower is Better)", fontweight="bold")
ax2.set_ylim(0, 1.0)
ax2.tick_params(axis="x", rotation=25)
ax2.legend()

plt.tight_layout()
plt.savefig("results/robustness_comparison_calibrated.png", dpi=200)
plt.close()
print("Saved calibrated charts to results/")