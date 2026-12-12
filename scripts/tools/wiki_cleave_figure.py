"""Draw the wiki's 'point after a cleave' schematic (docs/wiki/images/point-after-cleave.png): a cell with its xyz on
a side branch, the same after the side branch is cleaved off (the xyz goes with the cut-off piece), and the fix (a new
xyz on the main backbone). A drawing, not data. Colors: Okabe-Ito blue (the cell) and orange (the cut-off piece).
Usage: wiki_cleave_figure.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from faab.config import REPO  # noqa: E402

BLUE, ORANGE, INK, MUTED = "#0072B2", "#E69F00", "#1f2328", "#59636e"
OUT = os.path.join(REPO, "docs", "wiki", "images", "point-after-cleave.png")


def curve(p0, p1, p2, n=60):
    """a quadratic Bezier from p0 to p2, bent toward p1"""
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


BACKBONE = curve((1.0, 0.6), (1.5, 3.0), (1.0, 5.4))
TWIGS = [curve((1.22, 4.2), (0.6, 4.6), (0.2, 4.5)), curve((1.24, 4.6), (1.9, 5.0), (2.3, 4.8)),
         curve((1.2, 1.6), (0.7, 1.5), (0.3, 1.9)), curve((1.12, 5.0), (0.8, 5.5), (0.5, 5.6))]
SIDE = curve((1.27, 3.0), (2.4, 3.3), (3.3, 2.7))            # the side branch that is cleaved off
SIDE_TWIGS = [curve((2.5, 3.05), (2.7, 3.7), (3.1, 3.8)), curve((2.9, 2.9), (3.1, 2.3), (3.5, 2.2))]
OLD, NEW = SIDE[34], BACKBONE[20]


def draw(ax, cut, point, title, line):
    for c in [BACKBONE]:
        ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=7, solid_capstyle="round")
    for c in TWIGS:
        ax.plot(c[:, 0], c[:, 1], color=BLUE, lw=2.5, solid_capstyle="round")
    ax.add_patch(plt.Circle((1.0, 0.45), 0.42, color=BLUE))                      # soma
    col = ORANGE if cut else BLUE
    side = SIDE[9:] if cut else SIDE                                              # a gap at the cut
    ax.plot(side[:, 0], side[:, 1], color=col, lw=3.5, solid_capstyle="round")
    for c in SIDE_TWIGS:
        ax.plot(c[:, 0], c[:, 1], color=col, lw=2, solid_capstyle="round")
    if cut:
        g = SIDE[5]
        ax.plot([g[0] - 0.12, g[0] + 0.12], [g[1] + 0.3, g[1] - 0.3], color=INK, lw=1.6, ls=(0, (3, 2)))
        ax.text(g[0] + 0.02, g[1] + 0.42, "cut", color=INK, fontsize=10, ha="center")
    ax.plot(*point, "o", ms=13, mfc="white", mec=INK, mew=2.2, zorder=5)
    ax.plot(*point, "o", ms=4, color=INK, zorder=6)
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=8, fontweight="bold")
    ax.text(0.0, -0.45, line, fontsize=10.5, color=MUTED, va="top", linespacing=1.35)
    ax.set_xlim(-0.1, 3.9)
    ax.set_ylim(-1.5, 6.0)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 5.0), dpi=160)
    draw(axes[0], False, OLD, "1. Before the cleave", "The xyz is on a side branch.\nThe row points at the cell.")
    draw(axes[1], True, OLD, "2. After the cleave", "The side branch is cut off (orange).\nThe xyz went with it: the row now\npoints at the cut-off piece.")
    draw(axes[2], True, NEW, "3. Fixed", "A new xyz on the main backbone\nof the cell you kept (blue).")
    axes[0].annotate("xyz", OLD, (OLD[0] + 0.15, OLD[1] + 0.9), fontsize=11, color=INK, ha="center",
                     arrowprops=dict(arrowstyle="-", color=INK, lw=1, shrinkB=8))
    axes[1].annotate("xyz", OLD, (OLD[0] + 0.15, OLD[1] + 0.9), fontsize=11, color=INK, ha="center",
                     arrowprops=dict(arrowstyle="-", color=INK, lw=1, shrinkB=8))
    axes[2].annotate("new xyz", NEW, (NEW[0] - 0.95, NEW[1] + 0.5), fontsize=11, color=INK, ha="center",
                     arrowprops=dict(arrowstyle="-", color=INK, lw=1, shrinkB=8))
    fig.subplots_adjust(left=0.02, right=0.99, top=0.92, bottom=0.02, wspace=0.05)
    fig.savefig(OUT, facecolor="white")
    print("written", OUT)


if __name__ == "__main__":
    main()
