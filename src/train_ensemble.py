"""Week 3: find dima806's weak spots, then train and fairly test a second judge on top.

Run from the project root, after src/build_face_set.py:
    python src/train_ensemble.py

Three checks, from easy to hard:
  1. New people, familiar kinds of fakes (20% of the people are kept for testing).
  2. A kind of fake that was left out of training completely.
  3. A whole dataset, real photos included, that was left out of training.
Threshold is always 0.5. "Balanced" is the average of real-correct and fake-correct.
"""
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
data = dict(np.load(ROOT / "data" / "face_set.npz"))
fake, kind, source = data["fake"], data["kind"], data["source"]
webcam = source == "webcam"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))[:, None]


scores = np.hstack([logit(data["first_score"]), logit(data["second_score"])])
INPUTS = {
    "XGB: dima806 score + quality": np.hstack([scores[:, :1], data["quality"]]),
    "XGB: dima806 features": np.hstack([scores[:, :1], data["first_features"]]),
    "XGB: both models' features": np.hstack([scores, data["first_features"], data["second_features"]]),
    "Linear: both models' features": np.hstack([scores, data["first_features"], data["second_features"]]),
}


def new_model(name):
    if name.startswith("Linear"):
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000, class_weight="balanced"))
    return XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.3, min_child_weight=5, reg_lambda=5, random_state=0,
                         device="cuda" if torch.cuda.is_available() else "cpu")


def fit(name, rows):
    model = new_model(name)
    if name.startswith("Linear"):
        return model.fit(INPUTS[name][rows], fake[rows])
    # give real and fake equal total weight, whatever their counts
    weight = np.where(fake[rows] == 1, 0.5 / fake[rows].mean(), 0.5 / (1 - fake[rows].mean()))
    return model.fit(INPUTS[name][rows], fake[rows], sample_weight=weight)


def line(name, p, rows):
    said, truth = p >= 0.5, fake[rows]
    real_ok, fake_ok = np.mean(~said[truth == 0]), np.mean(said[truth == 1])
    print(f"  {name:32s} balanced {(real_ok + fake_ok) / 2:4.0%}  real-ok {real_ok:4.0%}  "
          f"fake-caught {fake_ok:4.0%}  AUC {roc_auc_score(truth, p):.2f}")


def compare(train, test):
    line("dima806 alone", data["first_score"][test], test)
    line("CommunityForensics alone", data["second_score"][test], test)
    line("Average of the two", (data["first_score"][test] + data["second_score"][test]) / 2, test)
    models = {}
    for name in INPUTS:
        models[name] = fit(name, train)
        line(name, models[name].predict_proba(INPUTS[name][test])[:, 1], test)
    return models


print("WEAK SPOTS: how often each model is right, with no training by us")
print(f"  {'kind':20s}{'faces':>6}{'dima806':>10}{'CommunityF':>12}")
for k in sorted(set(kind), key=lambda k: (fake[kind == k][0], k)):
    m = kind == k
    right = [np.mean((data[s][m] >= 0.5) == fake[m]) for s in ("first_score", "second_score")]
    print(f"  {k:20s}{m.sum():6d}{right[0]:10.0%}{right[1]:12.0%}")

print("\ndima806 by picture quality (balanced over real and fake, without openforensics and webcam)")
usable = ~webcam & (source != "openforensics")
for column, name in enumerate(["face_size", "sharpness", "brightness", "head_turn"]):
    values = data["quality"][:, column]
    cuts = np.nanquantile(values[usable], [1 / 3, 2 / 3])
    parts = []
    for label, m in (("low", values <= cuts[0]), ("mid", (values > cuts[0]) & (values <= cuts[1])),
                     ("high", values > cuts[1])):
        m = m & usable
        right = (data["first_score"][m] >= 0.5) == fake[m]
        parts.append(f"{label} {(right[fake[m] == 0].mean() + right[fake[m] == 1].mean()) / 2:.0%}")
    print(f"  {name:12s}", "  ".join(parts))

rows = np.where(~webcam)[0]
train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=0).split(rows, groups=data["person"][rows]))
train, test = rows[train], rows[test]
print(f"\nCHECK 1: new people, familiar fakes ({len(train)} train, {len(test)} test)")
models = compare(train, test)
print("  Webcam woman (all real), called real:")
print(f"    {'dima806 alone':32s} {np.mean(data['first_score'][webcam] < 0.5):4.0%}")
print(f"    {'CommunityForensics alone':32s} {np.mean(data['second_score'][webcam] < 0.5):4.0%}")
for name, model in models.items():
    print(f"    {name:32s} {np.mean(model.predict_proba(INPUTS[name][webcam])[:, 1] < 0.5):4.0%}")

print("\nCHECK 2: one kind of fake left out of training (test: that fake + unseen people's real photos)")
for k in ("face_swap", "inpainting", "text_to_image"):
    print(f" left out: {k}")
    compare(train[kind[train] != k], test[(kind[test] == k) | (kind[test] == "dff_real")])

print("\nCHECK 3: a whole dataset left out of training")
for s in ("stylegan", "dff", "openforensics"):
    print(f" left out: {s}")
    compare(rows[source[rows] != s], rows[source[rows] == s])
