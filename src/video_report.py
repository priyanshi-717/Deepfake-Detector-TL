"""Week 3: accuracy and confusion matrix report for videos: python src/video_report.py

Needs results/week3_video_scores.json (made by src/score_videos.py). No AI model is run here.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from collect_videos import METHODS
from detector import THRESHOLD, VIDEO_DIR
from face_pipeline import ROOT
from score_videos import SCORES
from video import video_verdict

MODELS = {"dima806": "dima806", "fine_tuned": "Our photo model", "video_model": "Our video model"}
# Videos that were never used to train, tune or choose a model. "small" = compressed copies
TESTS = {"test": "fresh", "test_compressed": "fresh_small",
         "celeb_df": "celeb_fresh", "celeb_df_compressed": "celeb_fresh_small"}
RULES = {                                          # ways to turn 16 frame scores into 1 video score
    "mean": np.mean,
    "median": np.median,
    "highest frame": np.max,
    "mean of top quarter": lambda s: np.mean(np.sort(s)[-max(1, len(s) // 4):]),
}


def load(split):
    return [row for row in json.loads(SCORES.read_text()) if row["split"] == split]


def usable(row, model):
    return [score for score in row[model] if score is not None]


def with_face(rows):
    """Only the videos with at least one clear face. The others have no score to measure."""
    return [row for row in rows if usable(row, "video_model")]


def video_scores(rows, model, rule="mean"):
    return np.array([RULES[rule](usable(row, model)) for row in rows])


def measure(rows, model):
    """All numbers for one model, forced to answer Real or Fake at the 0.5 threshold."""
    fake = np.array([row["kind"] != "real" for row in rows])
    kinds = np.array([row["kind"] for row in rows])
    scores = video_scores(rows, model)
    called_fake = scores >= THRESHOLD
    right = called_fake == fake

    # How much could luck change the accuracy? Re-draw the videos 2000 times and look.
    rng = np.random.default_rng(0)
    draws = [right[rng.integers(0, len(right), len(right))].mean() for _ in range(2000)]
    return {
        "videos": len(rows),
        "accuracy": right.mean(),
        "accuracy_95_percent_range": np.percentile(draws, [2.5, 97.5]).tolist(),
        "auc": roc_auc_score(fake, scores),
        "confusion": {"real_called_real": int((~fake & ~called_fake).sum()),
                      "real_called_fake": int((~fake & called_fake).sum()),
                      "fake_called_real": int((fake & ~called_fake).sum()),
                      "fake_called_fake": int((fake & called_fake).sum())},
        "right_by_kind": {kind: right[kinds == kind].mean() for kind in ["real", *METHODS, "Celeb-DF"] if kind in kinds},
    }


def app_answers(rows):
    """What the app really says, with its Not sure band: {true kind: {answer: count}}."""
    band = json.loads((VIDEO_DIR / "video.json").read_text())["not_sure"]
    table = {kind: {"Real": 0, "Not sure": 0, "AI-Manipulated": 0} for kind in ("real", "fake")}
    for row in rows:
        label = video_verdict(usable(row, "video_model"), band)[0]
        table["real" if row["kind"] == "real" else "fake"][label] += 1
    return table


def draw(report, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface = "#191919", "#666666", "#ffffff"
    colours = {"dima806": "#257de0", "fine_tuned": "#f47230", "video_model": "#00b894"}
    plt.rcParams.update({"font.family": "sans-serif", "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "figure.facecolor": surface,
                         "axes.facecolor": surface})
    figure = plt.figure(figsize=(13, 8.6))
    grid = figure.add_gridspec(2, 3, height_ratios=[1, 1.1], hspace=0.42, wspace=0.3)

    for column, (model, name) in enumerate(MODELS.items()):
        c = report["test"][model]["confusion"]
        table = np.array([[c["real_called_real"], c["real_called_fake"]],
                          [c["fake_called_real"], c["fake_called_fake"]]])
        axis = figure.add_subplot(grid[0, column])
        axis.imshow(table, cmap="Blues", vmin=0, vmax=table.sum(axis=1).max())
        for (y, x), count in np.ndenumerate(table):
            axis.text(x, y, count, ha="center", va="center", fontsize=20,
                      color="white" if count > 35 else ink)
        axis.set_xticks([0, 1], ["Real", "Fake"])
        axis.set_yticks([0, 1], ["Real", "Fake"])
        axis.set_xlabel("Model's answer")
        axis.set_ylabel("Truth")
        axis.set_title(f"{name}: {report['test'][model]['accuracy']:.0%} right", fontsize=12)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)

    axis = figure.add_subplot(grid[1, :])
    kinds = ["real", *METHODS]
    for offset, (model, name) in zip((-0.28, 0, 0.28), MODELS.items()):
        values = [100 * report["test"][model]["right_by_kind"][kind] for kind in kinds]
        places = np.arange(len(kinds)) + offset
        axis.bar(places, values, width=0.26, color=colours[model], label=name)
        for x, value in zip(places, values):
            axis.text(x, value + 2, f"{value:.0f}%", ha="center", fontsize=8.5)
    axis.set_xticks(range(len(kinds)), ["Real videos", *METHODS])
    axis.set_ylim(0, 112)
    axis.set_yticks([0, 25, 50, 75, 100])
    axis.set_ylabel("Videos judged correctly (%)")
    axis.set_title("Where each model succeeds and fails", fontsize=12, pad=28)
    axis.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.tick_params(length=0)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    figure.savefig(path, dpi=130, bbox_inches="tight")


def main():
    tune, tests = with_face(load("tune")), {name: load(side) for name, side in TESTS.items()}
    is_fake = [row["kind"] != "real" for row in tune]
    report = {
        "tune_auc_by_rule": {model: {rule: roc_auc_score(is_fake, video_scores(tune, model, rule))
                                     for rule in RULES} for model in MODELS},
        **{name: {model: measure(with_face(rows), model) for model in MODELS} for name, rows in tests.items()},
        "app_answers": {name: app_answers(rows) for name, rows in tests.items()},
    }
    (ROOT / "results" / "week3_video_report.json").write_text(json.dumps(report, indent=2) + "\n")
    draw(report, ROOT / "screenshots" / "week3_video_report.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
