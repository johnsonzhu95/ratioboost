"""Scale-free representation of financial statements.

Three views are built from a panel:

``level``
    ``asinh(x_a / x_b)`` for every unordered pair of monetary items. The item that is strictly
    positive more often becomes the denominator, so that each ratio is defined for as many rows
    as possible. Rows with a non-positive denominator are missing.
``dynamic``
    Change of every level feature since the previous period of the same entity.
``peer``
    Within-period percentile ranks of size, price and growth characteristics.

The level and dynamic views do not change when all monetary items of a row are multiplied by a
positive constant. The peer view does not change when a whole period is rescaled.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd

from .panel import Panel
from .schema import PanelSchema

VIEWS = ("level", "dynamic", "peer")


@dataclass(frozen=True)
class Feature:
    """One column of the design matrix and the items it is made of."""

    name: str
    view: str
    items: tuple[str, ...]


class RatioRepresentation:
    """Builds the level, dynamic and peer views.

    Parameters
    ----------
    views
        Subset of ``("level", "dynamic", "peer")``.
    anchor
        If given, only ratios to this single item are built (classical common-size scaling)
        instead of the exhaustive pairwise basis.
    include_raw
        Prepend the raw columns. The result is no longer scale-free; useful for ablations.
    """

    def __init__(
        self,
        views: Sequence[str] = VIEWS,
        anchor: str | None = None,
        include_raw: bool = False,
    ) -> None:
        if not views or not set(views) <= set(VIEWS):
            raise ValueError(f"views must be a non-empty subset of {VIEWS}")
        self.views = tuple(v for v in VIEWS if v in views)
        self.anchor = anchor
        self.include_raw = include_raw

    def fit(self, panel: Panel) -> RatioRepresentation:
        """Choose the orientation of every pair. Uses statement data only, never labels."""
        items = panel.schema.ratio_items
        if self.anchor is None:
            positive = {i: float(np.mean(panel.item(i) > 0)) for i in items}
            self.pairs_ = [_orient(a, b, positive) for a, b in combinations(items, 2)]
        else:
            if self.anchor not in items:
                raise ValueError(f"anchor {self.anchor!r} is not a monetary item")
            self.pairs_ = [(i, self.anchor) for i in items if i != self.anchor]
        self.schema_ = panel.schema
        self.features_ = self._describe()
        return self

    def _describe(self) -> list[Feature]:
        out: list[Feature] = []
        if self.include_raw:
            out += [Feature(c, "raw", (c,)) for c in self.schema_.raw]
        if "level" in self.views:
            out += [Feature(f"{a}/{b}", "level", (a, b)) for a, b in self.pairs_]
        if "dynamic" in self.views:
            out += [Feature(f"delta({a}/{b})", "dynamic", (a, b)) for a, b in self.pairs_]
        if "peer" in self.views:
            out += [Feature(f"rank({p.name})", "peer", (p.item,)) for p in self.schema_.peers]
        return out

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features_]

    def transform(self, panel: Panel, rows: np.ndarray | None = None) -> np.ndarray:
        """Design matrix (float32) for the given rows.

        Peer ranks always refer to the complete cross-section contained in ``panel``.
        """
        rows = np.arange(len(panel)) if rows is None else np.asarray(rows)
        blocks = []
        if self.include_raw:
            blocks.append(panel.matrix(self.schema_.raw, np.float32)[rows])
        if "level" in self.views or "dynamic" in self.views:
            level = self._level(panel, rows)
            if "level" in self.views:
                blocks.append(level)
            if "dynamic" in self.views:
                link = panel.previous[rows]
                before = self._level(panel, np.maximum(link, 0))
                before[link < 0] = np.nan
                blocks.append(level - before)
        if "peer" in self.views:
            blocks.append(self._peer(panel)[rows])
        return blocks[0] if len(blocks) == 1 else np.hstack(blocks)

    def fit_transform(self, panel: Panel) -> np.ndarray:
        return self.fit(panel).transform(panel)

    def _level(self, panel: Panel, rows: np.ndarray) -> np.ndarray:
        values = {i: panel.item(i)[rows] for i in {i for pair in self.pairs_ for i in pair}}
        out = np.empty((len(rows), len(self.pairs_)), dtype=np.float32)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for j, (a, b) in enumerate(self.pairs_):
                defined = values[b] > 0
                ratio = values[a] / np.where(defined, values[b], 1.0)
                out[:, j] = np.arcsinh(np.where(defined, ratio, np.nan))
        return out

    def _peer(self, panel: Panel) -> np.ndarray:
        columns = {}
        for peer in self.schema_.peers:
            x = panel.item(peer.item)
            with np.errstate(divide="ignore", invalid="ignore"):
                value = np.log(np.where(x > 0, x, np.nan))
            columns[peer.name] = value - panel.lag(value) if peer.kind == "growth" else value
        ranks = pd.DataFrame(columns).groupby(panel.time).rank(pct=True)
        return ranks.to_numpy(dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "views": list(self.views),
            "anchor": self.anchor,
            "include_raw": self.include_raw,
            "pairs": [list(p) for p in self.pairs_],
            "schema": self.schema_.to_dict(),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> RatioRepresentation:
        out = cls(state["views"], state["anchor"], state["include_raw"])
        out.pairs_ = [tuple(p) for p in state["pairs"]]
        out.schema_ = PanelSchema.from_dict(state["schema"])
        out.features_ = out._describe()
        return out


def _orient(a: str, b: str, positive: dict[str, float]) -> tuple[str, str]:
    """(numerator, denominator); ties are broken alphabetically."""
    first_is_numerator = positive[a] < positive[b] or (positive[a] == positive[b] and a > b)
    return (a, b) if first_is_numerator else (b, a)
