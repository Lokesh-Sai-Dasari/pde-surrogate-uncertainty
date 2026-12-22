"""Figures written by the run. All plotting lives here."""

import matplotlib
matplotlib.use("Agg")   # draw to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, NullFormatter

from .metrics import selective_prediction

BLUE, ORANGE = "#257de0", "#f47230"
GRAY, LIGHT_GRAY, TEXT = "#8a8a8a", "#d9d9d9", "#191919"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "axes.edgecolor": GRAY, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": "#ececec", "grid.linewidth": 0.6, "lines.linewidth": 2.0,
    "savefig.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def plot_examples(examples, path, note=""):
    """One row per test set: permeability, exact pressure, prediction, error, disagreement.

    examples: list of dicts with keys name, a, truth, mean, spread, error.
    """
    columns = ["log permeability", "exact pressure", "ensemble prediction",
               "absolute error", "member disagreement (std)"]
    fig, axes = plt.subplots(len(examples), 5, figsize=(14, 2.6 * len(examples)), squeeze=False,
                             constrained_layout=True)
    for row, example in enumerate(examples):
        log_a = np.log(example["a"])
        limit = np.abs(log_a).max()
        pressure_max = max(example["truth"].max(), example["mean"].max())
        panels = [
            (log_a, dict(cmap="RdBu_r", vmin=-limit, vmax=limit)),
            (example["truth"], dict(cmap="Blues", vmin=0, vmax=pressure_max)),
            (example["mean"], dict(cmap="Blues", vmin=0, vmax=pressure_max)),
            (np.abs(example["mean"] - example["truth"]), dict(cmap="Oranges", vmin=0)),
            (example["spread"], dict(cmap="Oranges", vmin=0)),
        ]
        for col, (field, style) in enumerate(panels):
            ax = axes[row, col]
            # Transpose so x runs to the right and y runs up, matching a[i, j] = a(x_i, y_j).
            image = ax.imshow(field.T, origin="lower", extent=(0, 1, 0, 1), **style)
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(columns[col])
        axes[row, 0].set_ylabel(f"{example['name']}\nrel. L2 error {example['error']:.3f}")
    fig.suptitle("One typical case (median error) from each test set" + note)
    fig.savefig(path)
    plt.close(fig)


def plot_uncertainty_vs_error(per_set, path, note=""):
    """Scatter of ensemble disagreement against true error, one panel per test set.

    per_set: {name: dict(errors, uncertainty, spearman)}.
    """
    names = list(per_set)
    fig, axes = plt.subplots(1, len(names), figsize=(3.4 * len(names), 3.4),
                             sharex=True, sharey=True, squeeze=False, constrained_layout=True)
    all_u = np.concatenate([per_set[name]["uncertainty"] for name in names])
    all_e = np.concatenate([per_set[name]["errors"] for name in names])
    for ax, name in zip(axes[0], names):
        ax.scatter(all_u, all_e, s=5, color=LIGHT_GRAY, linewidths=0, rasterized=True)
        ax.scatter(per_set[name]["uncertainty"], per_set[name]["errors"], s=7, color=BLUE,
                   linewidths=0, rasterized=True)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())   # keep the tick labels from colliding
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(True)
        ax.set_title(f"{name}\nSpearman {per_set[name]['spearman']:.2f}")
        ax.set_xlabel("ensemble disagreement")
    axes[0, 0].set_ylabel("true relative L2 error")
    fig.suptitle("Does disagreement track error? Blue = this set, gray = all sets" + note)
    fig.savefig(path)
    plt.close(fig)


def plot_selective_prediction(populations, solver_seconds, surrogate_seconds, path, note=""):
    """Mean error of the hybrid as more cases are handed back to the exact solver.

    populations: {title: dict(errors, uncertainty)}.
    """
    fractions = np.linspace(0.0, 0.5, 51)
    fig, axes = plt.subplots(1, len(populations), figsize=(5.2 * len(populations), 3.8),
                             squeeze=False, constrained_layout=True)
    for ax, (title, values) in zip(axes[0], populations.items()):
        rows = selective_prediction(values["errors"], values["uncertainty"], fractions,
                                    solver_seconds, surrogate_seconds)
        percent = 100 * fractions
        ax.plot(percent, [r["random_hybrid_mean_error"] for r in rows], color=GRAY,
                linestyle="--", label="defer at random")
        ax.plot(percent, [r["hybrid_mean_error"] for r in rows], color=BLUE,
                label="defer the most uncertain")
        ax.plot(percent, [r["oracle_hybrid_mean_error"] for r in rows], color=ORANGE,
                linestyle=":", label="defer the truly worst (best possible)")
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 50)
        ax.grid(True)
        ax.set_title(title)
        ax.set_xlabel("cases sent back to the exact solver (%)")
    axes[0, 0].set_ylabel("mean relative L2 error of the hybrid")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Selective prediction" + note)
    fig.savefig(path)
    plt.close(fig)


def plot_training(histories, path, note=""):
    """Validation error per epoch for every ensemble member."""
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for history in histories:
        ax.plot([h["epoch"] for h in history], [h["val_relative_l2"] for h in history],
                color=BLUE, alpha=0.6, marker="o", markersize=3)
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, which="both")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation relative L2 error")
    ax.set_title("Training progress (one line per ensemble member)" + note)
    fig.savefig(path)
    plt.close(fig)
