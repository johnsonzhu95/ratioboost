"""Explanations at the level of features, statement items, groups and views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .representation import Feature


def attribution_map(features: list[Feature], items: tuple[str, ...]) -> np.ndarray:
    """Row-stochastic matrix that passes feature attributions on to items.

    A ratio hands one half of its attribution to its numerator and one half to its denominator.
    This is the only linear split that conserves the total and does not depend on which of the
    two items is written on top.
    """
    position = {item: j for j, item in enumerate(items)}
    out = np.zeros((len(features), len(items)))
    for i, feature in enumerate(features):
        for item in feature.items:
            out[i, position[item]] += 1.0 / len(feature.items)
    return out


@dataclass
class Explanation:
    """Additive attributions in log-odds units.

    ``contributions.sum(axis=1) + baseline`` equals the model output, and the item, group and view
    aggregates conserve this sum.
    """

    contributions: np.ndarray
    baseline: np.ndarray
    inputs: np.ndarray
    features: list[Feature]
    item_names: tuple[str, ...]
    groups: dict[str, tuple[str, ...]]
    rows: np.ndarray

    @property
    def output(self) -> np.ndarray:
        return self.contributions.sum(axis=1) + self.baseline

    def by_feature(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.contributions, index=self.rows, columns=[f.name for f in self.features]
        )

    def by_item(self) -> pd.DataFrame:
        mapping = attribution_map(self.features, self.item_names)
        values = self.contributions @ mapping
        return pd.DataFrame(values, index=self.rows, columns=list(self.item_names))

    def by_group(self) -> pd.DataFrame:
        items = self.by_item()
        if not self.groups:
            return items
        return pd.DataFrame({g: items[list(m)].sum(axis=1) for g, m in self.groups.items()})

    def by_view(self) -> pd.DataFrame:
        names = list(dict.fromkeys(f.view for f in self.features))
        view = np.array([f.view for f in self.features])
        columns = {n: self.contributions[:, view == n].sum(axis=1) for n in names}
        return pd.DataFrame(columns, index=self.rows)

    def importance(self, level: str = "item") -> pd.Series:
        """Mean absolute attribution, sorted, at the chosen level."""
        return self.at(level).abs().mean().sort_values(ascending=False)

    def at(self, level: str) -> pd.DataFrame:
        try:
            method = {
                "feature": self.by_feature,
                "item": self.by_item,
                "group": self.by_group,
                "view": self.by_view,
            }[level]
        except KeyError:
            raise ValueError("level must be 'feature', 'item', 'group' or 'view'") from None
        return method()

    def reasons(self, row: int, top: int = 8) -> pd.DataFrame:
        """Largest contributions of one row with the underlying values in natural units.

        ``value`` is the ratio for level features, the change on the asinh scale for dynamic
        features and the percentile rank for peer features. ``typical`` is the median over all
        explained rows.
        """
        i = self._locate(row)
        order = np.argsort(-np.abs(self.contributions[i]))[:top]
        with np.errstate(all="ignore"):
            typical = np.array([np.nanmedian(self.inputs[:, j]) for j in order])
        table = []
        for j, middle in zip(order, typical, strict=True):
            feature, value = self.features[j], float(self.inputs[i, j])
            if feature.view == "level":
                value, middle = np.sinh(value), np.sinh(middle)
            table.append(
                {
                    "feature": feature.name,
                    "view": feature.view,
                    "value": value,
                    "typical": float(middle),
                    "contribution": float(self.contributions[i, j]),
                }
            )
        return pd.DataFrame(table)

    def memo(self, row: int, title: str | None = None, top: int = 8) -> str:
        """Short Markdown note for one row, suitable for a case file."""
        i = self._locate(row)
        items = self.by_item().iloc[i].sort_values(key=np.abs, ascending=False).head(5)
        groups = self.by_group().iloc[i].sort_values(key=np.abs, ascending=False)
        lines = [
            f"### {title or f'Row {row}'}",
            "",
            f"Model output {self.output[i]:+.2f} log-odds, baseline {self.baseline[i]:+.2f}.",
            "",
            "| Relation | Value | Typical | Contribution |",
            "|---|---:|---:|---:|",
        ]
        for r in self.reasons(row, top).itertuples():
            lines.append(
                f"| {r.feature} | {r.value:.3g} | {r.typical:.3g} | {r.contribution:+.3f} |"
            )
        lines += ["", "Items: " + ", ".join(f"{k} ({v:+.2f})" for k, v in items.items()) + "."]
        lines += ["", "Groups: " + ", ".join(f"{k} ({v:+.2f})" for k, v in groups.items()) + "."]
        return "\n".join(lines) + "\n"

    def _locate(self, row: int) -> int:
        hit = np.flatnonzero(self.rows == row)
        if len(hit) == 0:
            raise KeyError(f"row {row} is not part of this explanation")
        return int(hit[0])
