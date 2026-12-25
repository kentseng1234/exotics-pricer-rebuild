"""Phase 1 plots: the floating-strike lookback put, priced three ways.

Run from the repo root:  python -m scripts.phase1
Writes PNGs to outputs/.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from pricers.lookback import lookback_put_closed_form, lookback_put_tree

# Base case
S0, R, Q, SIGMA, T = 100.0, 0.05, 0.0, 0.25, 1.0

OUT = Path(__file__).resolve().parent.parent / "outputs"

# Colours: one data hue, a neutral for reference lines, text inks for labels.
BLUE = "#257de0"
BLUE_LIGHT = "#b6d5f8"
REFERENCE = "#666666"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e5e5e5"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=12)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_SECONDARY)


def reference_line(ax, value, label):
    ax.axhline(value, color=REFERENCE, linewidth=1.2, linestyle="--")
    ax.annotate(
        f"{label} {value:.2f}",
        xy=(1.0, value),
        xycoords=("axes fraction", "data"),
        xytext=(0, 5),
        textcoords="offset points",
        ha="right",
        va="bottom",
        color=INK_SECONDARY,
        fontsize=9,
    )


def plot_tree_convergence(closed):
    """Tree price against the number of steps, with the closed form as a horizontal line."""
    steps = np.unique(np.geomspace(4, 800, 45).astype(int))
    prices = [lookback_put_tree(S0, R, Q, SIGMA, T, int(n)) for n in steps]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(steps, prices, color=BLUE, linewidth=2, marker="o", markersize=4)
    reference_line(ax, closed, "Closed form (continuous)")
    ax.set_xscale("log")
    ax.set_xticks([4, 10, 25, 50, 100, 200, 400, 800])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off()
    ax.annotate(
        f"n = {steps[-1]}: {prices[-1]:.2f}",
        xy=(steps[-1], prices[-1]),
        xytext=(0, -24),
        textcoords="offset points",
        ha="right",
        color=INK,
        fontsize=9,
    )
    style(ax, "Lookback put on a CRR tree: price rises towards the formula", "Tree steps n (log scale)", "Price")
    fig.tight_layout()
    path = OUT / "phase1_tree_convergence.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main():
    OUT.mkdir(exist_ok=True)
    closed = lookback_put_closed_form(S0, R, Q, SIGMA, T)
    print(plot_tree_convergence(closed))


if __name__ == "__main__":
    main()
