"""Plot in-domain vs own-image AUC for each model and view.

Usage: python -m eval.plot_findings
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv("eval/results/match_framing.csv")
models = list(df["model"].unique())
views = ["full", "pad0.25", "matched"]
colors = {"full": "#4c72b0", "pad0.25": "#dd8452", "matched": "#55a868"}
groups = [
    ("kaggle", "auc_all", "Kaggle test\n(in-domain)"),
    ("own", "auc_gan_fake", "Own images:\nGAN"),
    ("own", "auc_diffusion_fake", "Own images:\ndiffusion"),
]

fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4.2), sharey=True)
for ax, m in zip(np.atleast_1d(axes), models):
    x = np.arange(len(groups))
    w = 0.26
    for i, v in enumerate(views):
        vals = []
        for ds, col, _ in groups:
            row = df[(df["model"] == m) & (df["dataset"] == ds) & (df["view"] == v)]
            vals.append(float(row[col].iloc[0]) if len(row) else np.nan)
        ax.bar(x + (i - 1) * w, vals, w, label=v, color=colors[v])
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in groups], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title(m)
np.atleast_1d(axes)[0].set_ylabel("AUC (real vs fake)")
np.atleast_1d(axes)[0].legend(title="input view", fontsize=8)
fig.suptitle("Pre-trained detectors: strong in-domain, chance on own images once framing is matched "
             "(dashed = chance)", fontsize=10)
fig.tight_layout()
fig.savefig("eval/results/framing_findings.png", dpi=150)
print("Saved eval/results/framing_findings.png")
