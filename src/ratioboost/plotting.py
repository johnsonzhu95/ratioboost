"""Figures for benchmark results and explanations. Requires ``matplotlib``."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes

from .explain import Explanation

ACCENT = "#a6192e"
MUTED = ("#1f4e79", "#4c8c2b", "#6b4c9a", "#c77700", "#2a8c8c", "#7a5230", "#444444", "#b04f8a")


def budget_curves(
    table: pd.DataFrame, highlight: str, metric: str = "ndcg", ax: Axes | None = None
) -> Axes:
    """Metric against the inspected share. ``table`` comes from ``Results.budgets()``."""
    ax = ax or plt.subplots(figsize=(5.5, 3.4))[1]
    others = [d for d in table["detector"].unique() if d != highlight]
    for i, name in enumerate([*others, highlight]):
        part = table[table["detector"] == name]
        main = name == highlight
        ax.plot(
            100 * part["budget"],
            part[metric],
            marker="o",
            markersize=4 if main else 3,
            linewidth=2.4 if main else 1.1,
            color=ACCENT if main else MUTED[i % len(MUTED)],
            linestyle="-" if main or i < len(MUTED) else "--",
            label=name,
        )
    ticks = sorted(100 * table["budget"].unique())
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Inspected share of entities (%)")
    ax.set_ylabel({"ndcg": "NDCG", "sensitivity": "Sensitivity"}.get(metric, metric.capitalize()))
    _clean(ax)
    return ax


def importance_bars(
    explanation: Explanation, level: str = "item", top: int = 15, ax: Axes | None = None
) -> Axes:
    """Mean absolute attribution of the most important units."""
    values = explanation.importance(level).head(top)[::-1]
    ax = ax or plt.subplots(figsize=(5, 0.28 * len(values) + 0.8))[1]
    ax.barh(values.index, values.to_numpy(), color=ACCENT, height=0.7)
    ax.set_xlabel("Mean |attribution| (log-odds)")
    _clean(ax)
    return ax


def reason_bars(explanation: Explanation, row: int, top: int = 10, ax: Axes | None = None) -> Axes:
    """Largest contributions of a single row."""
    table = explanation.reasons(row, top)[::-1]
    ax = ax or plt.subplots(figsize=(5, 0.3 * len(table) + 0.8))[1]
    colors = np.where(table["contribution"] > 0, ACCENT, MUTED[0])
    ax.barh(table["feature"], table["contribution"], color=colors, height=0.7)
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set_xlabel("Contribution (log-odds)")
    _clean(ax)
    return ax


def _clean(ax: Axes, sides: Sequence[str] = ("top", "right")) -> None:
    for side in sides:
        ax.spines[side].set_visible(False)
