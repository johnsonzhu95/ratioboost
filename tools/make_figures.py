"""Regenerate the figures in docs/assets from the tables in results/."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ratioboost.plotting import budget_curves

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
SHOWN = [
    "RatioBoost",
    "AGX",
    "TRACE",
    "RUSBoost (raw)",
    "XGBoost",
    "LightGBM (raw)",
    "Logit (ratios)",
]


def overview() -> None:
    fig, ax = plt.subplots(figsize=(9.2, 3.5))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, text: str, color: str) -> None:
        style = "round,pad=0.3,rounding_size=1"
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=color, ec="#444444", lw=0.8))
        lines = text.count("\n") + 1 if text else 0
        middle = y + h / 2
        ax.text(
            x + w / 2,
            middle + 1.15 * lines,
            title,
            ha="center",
            va="center",
            weight="bold",
            size=8.5,
        )
        ax.text(x + w / 2, middle - 1.4, text, ha="center", va="center", size=7.6, linespacing=1.25)

    def arrow(x0: float, y0: float, x1: float, y1: float) -> None:
        style = {"arrowstyle": "-|>", "mutation_scale": 10, "lw": 0.9, "color": "#444444"}
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), **style))

    box(
        1, 13, 15, 14, "Panel + schema", "entity, period,\nitems, groups,\nlabels, cases", "#f2f2f2"
    )
    box(24, 28, 21, 10, "Level view", "asinh(a / b)\nfor all item pairs", "#fbe3d6")
    box(24, 15, 21, 10, "Dynamic view", "change of every ratio\nsince last period", "#fbe3d6")
    box(24, 2, 21, 10, "Peer view", "within-period ranks of\nsize, price, growth", "#fbe3d6")
    box(53, 13, 16, 14, "Boosted trees", "several seeds,\nranks averaged\nper period", "#d9e8f5")
    box(77, 28, 22, 10, "Shortlist", "top k entities\nunder a budget", "#dff0d8")
    box(77, 15, 22, 10, "Explanations", "feature, item,\ngroup, view", "#fdf0c4")
    box(77, 2, 22, 10, "Audits", "unit change, stability,\nfaithfulness", "#fdf0c4")
    for y in (33, 20, 7):
        arrow(16.6, 20, 23.4, y)
        arrow(45.6, y, 52.4, 20)
        arrow(69.6, 20, 76.4, y)
    fig.savefig(ASSETS / "overview.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def budgets() -> None:
    table = pd.read_csv(ROOT / "results" / "aaer" / "main" / "budgets.csv")
    table = table[table["detector"].isin(SHOWN)]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), gridspec_kw={"wspace": 0.28})
    for ax, metric in zip(axes, ("ndcg", "sensitivity"), strict=True):
        budget_curves(table, "RatioBoost", metric, ax)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(name) for name in SHOWN]
    fig.legend(
        [handles[i] for i in order],
        SHOWN,
        loc="upper center",
        ncol=len(SHOWN),
        frameon=False,
        fontsize=7.6,
        columnspacing=1.2,
        handletextpad=0.5,
    )
    fig.savefig(ASSETS / "budgets.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    overview()
    budgets()
