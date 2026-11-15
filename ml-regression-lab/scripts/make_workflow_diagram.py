"""Render the workflow diagram shown in the README.

    python scripts/make_workflow_diagram.py

Writes ``docs/workflow.png``. The diagram is documentation, not a result, so it
is committed to the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT  # noqa: E402
from src.plots import AQUA, AXIS, BLUE, INK, INK_SOFT, ORANGE  # noqa: E402

BOX_STYLE = "round,pad=0,rounding_size=0.16"


def box(ax, x, y, width, height, title, subtitle, color, fill="white"):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), width, height,
            boxstyle=BOX_STYLE, linewidth=1.8,
            edgecolor=color, facecolor=fill,
        )
    )
    ax.text(x + width / 2, y + height * 0.62, title,
            ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(x + width / 2, y + height * 0.26, subtitle,
            ha="center", va="center", fontsize=9, color=INK_SOFT)


def arrow(ax, start, end, color=AXIS, style="-"):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle="-|>", mutation_scale=14,
            linewidth=1.6, color=color, linestyle=style,
            shrinkA=2, shrinkB=2,
        )
    )


def main() -> None:
    fig, ax = plt.subplots(figsize=(11.6, 4.1))
    ax.set_xlim(0, 11.7)
    ax.set_ylim(0, 4.0)
    ax.axis("off")

    w, h = 2.4, 1.1

    box(ax, 0.2, 1.6, w, h, "Raw data", "20,640 block groups", BLUE)
    box(ax, 3.1, 1.6, w, h, "Split first", "80 / 20, fixed seed", BLUE)

    box(ax, 6.0, 2.7, w, h, "Explore + select", "EDA · nested CV", AQUA)
    box(ax, 8.9, 2.7, w, h, "Fit", "on the full training set", AQUA)
    box(ax, 6.0, 0.5, w, h, "Test set", "sealed until the end", ORANGE, fill="#fdf3ee")
    box(ax, 8.9, 0.5, w, h, "Final evaluation", "MAE · RMSE · R²", ORANGE, fill="#fdf3ee")

    arrow(ax, (2.60, 2.15), (3.10, 2.15))
    arrow(ax, (5.50, 2.32), (6.00, 3.05), color=AQUA)
    arrow(ax, (5.50, 1.98), (6.00, 1.25), color=ORANGE)
    arrow(ax, (8.40, 3.25), (8.90, 3.25), color=AQUA)
    arrow(ax, (8.40, 1.05), (8.90, 1.05), color=ORANGE, style=(0, (4, 3)))
    arrow(ax, (10.10, 2.70), (10.10, 1.60), color=AQUA)

    ax.text(5.68, 2.76, "training set", fontsize=9, color=INK_SOFT, ha="right")
    ax.text(5.68, 1.52, "test set", fontsize=9, color=INK_SOFT, ha="right")
    ax.text(10.22, 2.15, "fitted models", fontsize=9, color=INK_SOFT, ha="left")
    ax.text(
        5.85, 0.06,
        "Every model in this repository uses this same split, so results stay comparable.",
        fontsize=9.5, color=INK_SOFT, ha="center",
    )

    output = PROJECT_ROOT / "docs" / "workflow.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
