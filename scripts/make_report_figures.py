"""Draw the report figures from the exported training logs.

Reads logs/train_loss.csv and logs/dev_metrics.csv (exported from the WandB run
by scripts/export_wandb_logs.py) and writes two PNG figures into figures/.
"""

from pathlib import Path

import matplotlib

# Selecting the non-interactive backend has to happen before pyplot is imported,
# which is why the three imports below sit past the top of the file.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "logs"
FIGS = ROOT / "figures"
FIGS.mkdir(exist_ok=True)

EPOCH_LEN = 1586
EVAL_EER = 7.9399
BEST_EPOCH = 5

SERIES_1 = "#2a78d6"  # blue
SERIES_2 = "#eb6834"  # orange
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "medium",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.dpi": 200,
    }
)


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=3, width=0.8)
    ax.set_axisbelow(True)


def mark_epochs(ax, n_epochs=6):
    for e in range(1, n_epochs):
        ax.axvline(e * EPOCH_LEN, color=GRID, linewidth=0.6, zorder=0)


def plain_log_ticks(ax, values, labels=None):
    ax.yaxis.set_major_locator(FixedLocator(values))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    if labels is None:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_major_formatter(FixedFormatter(labels))


def figure_loss(train, dev):
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.set_yscale("log")
    ax.grid(axis="y")
    mark_epochs(ax)

    ax.plot(
        train["_step"],
        train["loss_train"],
        color=SERIES_1,
        linewidth=1.6,
        label="train (mean of last 50 iterations)",
        solid_capstyle="round",
    )
    ax.plot(
        dev["_step"],
        dev["loss_dev"],
        color=SERIES_2,
        linewidth=1.6,
        marker="o",
        markersize=5.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.4,
        label="dev (full partition, end of epoch)",
    )

    ax.set_xlabel("training iteration")
    ax.set_ylabel("weighted cross-entropy")
    ax.set_title("Training and development loss")
    ax.set_xlim(-150, 6 * EPOCH_LEN + 150)
    floor = min(train["loss_train"].min(), dev["loss_dev"].min()) * 0.6
    ax.set_ylim(floor, 3.0)
    plain_log_ticks(ax, [0.0001, 0.001, 0.01, 0.1, 1.0])

    top = ax.secondary_xaxis("top")
    top.set_xticks([(e - 0.5) * EPOCH_LEN for e in range(1, 7)])
    top.set_xticklabels([f"epoch {e}" for e in range(1, 7)])
    top.tick_params(length=0, labelsize=8, colors=MUTED, labelcolor=MUTED)
    top.spines["top"].set_visible(False)

    ax.legend(loc="upper right", fontsize=8, labelcolor=INK_2)
    out = FIGS / "loss_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def figure_eer(dev):
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax.set_yscale("log")
    ax.grid(axis="y")

    epochs = dev["epoch"].to_numpy()
    eer = dev["EER_dev"].to_numpy()

    ax.axhline(EVAL_EER, color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)))
    ax.annotate(
        f"eval partition, unseen attacks: {EVAL_EER:.2f}%",
        xy=(epochs[0], EVAL_EER),
        xytext=(0, 7),
        textcoords="offset points",
        color=INK_2,
        fontsize=8.5,
    )

    ax.plot(
        epochs,
        eer,
        color=SERIES_1,
        linewidth=1.6,
        marker="o",
        markersize=5.5,
        markeredgecolor=SURFACE,
        markeredgewidth=1.4,
        label="dev partition, attacks A01 to A06",
    )

    best = dev.loc[dev["epoch"] == BEST_EPOCH].iloc[0]
    ax.annotate(
        f"selected checkpoint\n{best['EER_dev']:.4f}%",
        xy=(best["epoch"], best["EER_dev"]),
        xytext=(-52, 4),
        textcoords="offset points",
        color=INK_2,
        fontsize=8.5,
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8),
    )

    ax.set_xlabel("epoch")
    ax.set_ylabel("EER, %")
    ax.set_title("Equal error rate after every epoch")
    ax.set_xticks(list(epochs))
    ax.set_xlim(0.7, 6.5)
    ax.set_ylim(0.004, 20)
    plain_log_ticks(ax, [0.005, 0.05, 0.5, EVAL_EER], ["0.005", "0.05", "0.5", "7.94"])
    ax.legend(loc="lower left", fontsize=8, labelcolor=INK_2)

    out = FIGS / "eer_curve.png"
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def main():
    train = pd.read_csv(LOGS / "train_loss.csv")
    dev = pd.read_csv(LOGS / "dev_metrics.csv")
    dev["epoch"] = (dev["_step"] / EPOCH_LEN).round().astype(int)
    figure_loss(train, dev)
    figure_eer(dev)


if __name__ == "__main__":
    main()
