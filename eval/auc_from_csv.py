"""Threshold-free AUC (real vs each fake group) from the framing sweep CSV.

AUC 0.5 = chance, below 0.5 = ranking is inverted.
Usage: python -m eval.auc_from_csv
"""
import pandas as pd
from sklearn.metrics import roc_auc_score

df = pd.read_csv("eval/results/framing_sweep.csv")
rows = []
for (model, view), g in df.groupby(["model", "view"]):
    real = g[g["group"] == "real"]
    for fake_group in ["gan_fake", "diffusion_fake"]:
        fake = g[g["group"] == fake_group]
        if real.empty or fake.empty:
            continue
        y = [0] * len(real) + [1] * len(fake)
        s = list(real["p_fake"]) + list(fake["p_fake"])
        rows.append({"model": model, "view": view, "real_vs": fake_group,
                     "auc": roc_auc_score(y, s)})

table = pd.DataFrame(rows).pivot_table(index=["model", "view"],
                                       columns="real_vs", values="auc").round(3)
print(table.to_string())
