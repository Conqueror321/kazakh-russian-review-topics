"""Draw the loss curves and confusion matrices from the saved results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix

from common import LABELS

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
TRAIN, VAL = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#257de0", "#0e3d7e"])
TITLES = {"lstm": "LSTM from scratch", "distilbert": "Fine-tuned DistilBERT"}
OUT = Path("results/figures")


def runs_of(model):
    """Names of the runs that were evaluated on the test set."""
    return sorted(path.stem for path in Path("results/test_predictions").glob(f"{model}_seed*.csv"))


def loss_curves():
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for axis, (model, title) in zip(axes, TITLES.items()):
        curves = [pd.read_csv(f"results/curves/{run}.csv").set_index("epoch") for run in runs_of(model)]
        for column, color, name in (("train_loss", TRAIN, "training"), ("val_loss", VAL, "validation")):
            for curve in curves:  # thin lines are single seeds
                axis.plot(curve.index, curve[column], color=color, linewidth=0.8, alpha=0.35)
            mean = sum(curve[column] for curve in curves) / len(curves)
            axis.plot(mean.index, mean, color=color, linewidth=2, label=f"{name}, mean of {len(curves)} seeds")
        axis.set_title(title, loc="left", fontsize=11, color=INK)
        axis.set_xlabel("Epoch", color=MUTED)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_ylim(0)
    axes[0].set_ylabel("Weighted cross-entropy loss", color=MUTED)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=MUTED, loc="upper left")
    save(figure, axes, "loss_curves.png")


def confusion_matrices():
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    for axis, (model, title) in zip(axes, TITLES.items()):
        tables = [pd.read_csv(f"results/test_predictions/{run}.csv") for run in runs_of(model)]
        df = pd.concat(tables)
        shares = confusion_matrix(df["label"], df["predicted"], labels=LABELS, normalize="true")
        axis.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
        for row in range(len(LABELS)):
            for column in range(len(LABELS)):
                share = shares[row, column]
                axis.text(column, row, f"{share:.0%}", ha="center", va="center", fontsize=10,
                          color="white" if share > 0.5 else INK)
        axis.set_title(f"{title}, {len(tables)} seeds", loc="left", fontsize=11, color=INK)
        axis.set_xticks(range(len(LABELS)), LABELS, rotation=30, ha="right")
        axis.set_yticks(range(len(LABELS)), LABELS)
        axis.set_xlabel("Predicted topic", color=MUTED)
    axes[0].set_ylabel("True topic", color=MUTED)
    save(figure, axes, "confusion_matrices.png")


def save(figure, axes, name):
    for axis in axes:
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=MUTED, length=0, labelsize=9)
    OUT.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=200, facecolor="white")
    print(f"Saved {OUT / name}")


if __name__ == "__main__":
    loss_curves()
    confusion_matrices()
