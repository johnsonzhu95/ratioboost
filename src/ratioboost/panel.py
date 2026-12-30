"""Panel container: a data frame, its schema and the links between consecutive periods."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .schema import PanelSchema


class Panel:
    """Entity-period data aligned with a :class:`PanelSchema`.

    Rows keep the order of the input frame; every method that takes or returns ``rows`` refers to
    integer positions in that order.
    """

    def __init__(self, frame: pd.DataFrame, schema: PanelSchema) -> None:
        if missing := [c for c in schema.columns if c not in frame.columns]:
            raise KeyError(f"columns missing from the data frame: {missing}")
        self.frame = frame.reset_index(drop=True)
        self.schema = schema
        time = self.frame[schema.time]
        if time.isna().any() or not np.all(np.mod(time.to_numpy(dtype=float), 1) == 0):
            raise ValueError(f"time column {schema.time!r} must contain integers without gaps")
        self.time = time.to_numpy(dtype=np.int64)
        self.entity = pd.factorize(self.frame[schema.entity])[0]
        self.previous = self._link_previous()

    def _link_previous(self) -> np.ndarray:
        order = np.lexsort((self.time, self.entity))
        entity, time = self.entity[order], self.time[order]
        same = entity[1:] == entity[:-1]
        if np.any(same & (time[1:] == time[:-1])):
            raise ValueError("duplicate (entity, time) rows")
        linked = same & (time[1:] - time[:-1] == self.schema.time_step)
        previous = np.full(len(order), -1, dtype=np.int64)
        previous[order[1:][linked]] = order[:-1][linked]
        return previous

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def periods(self) -> list[int]:
        return np.unique(self.time).tolist()

    def rows(self, period: int | Sequence[int]) -> np.ndarray:
        """Positions of all rows of one or several periods."""
        return np.flatnonzero(np.isin(self.time, np.atleast_1d(period)))

    def item(self, name: str) -> np.ndarray:
        """Values of a raw or derived item as float64."""
        if name in self.schema.products:
            left, right = self.schema.products[name]
            return self.item(left) * self.item(right)
        return self.frame[name].to_numpy(dtype=np.float64)

    def matrix(self, names: Sequence[str], dtype: type = np.float64) -> np.ndarray:
        return np.column_stack([self.item(n) for n in names]).astype(dtype, copy=False)

    def lag(self, values: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """Values of the previous period, NaN where no previous period is available."""
        link = self.previous if rows is None else self.previous[rows]
        out = np.asarray(values)[link].copy()
        out[link < 0] = np.nan
        return out

    @property
    def labels(self) -> np.ndarray:
        """Labels as floats; NaN marks context rows without a label."""
        if self.schema.label is None:
            raise ValueError("the schema does not declare a label column")
        return self.frame[self.schema.label].to_numpy(dtype=np.float64)

    @property
    def cases(self) -> np.ndarray | None:
        """Integer event identifiers, -1 where a row belongs to no event."""
        if self.schema.case is None:
            return None
        return pd.factorize(self.frame[self.schema.case])[0]

    def rescaled(self, factor: float, rows: np.ndarray | None = None) -> Panel:
        """Copy in which the monetary unit of the given rows is changed by ``factor``."""
        if factor <= 0:
            raise ValueError("factor must be positive")
        frame = self.frame.copy()
        rows = np.arange(len(self)) if rows is None else np.asarray(rows)
        multiplier = np.ones(len(self))
        multiplier[rows] = factor
        for column in self.schema.scaled_columns:
            frame[column] = frame[column].to_numpy(dtype=np.float64) * multiplier
        return Panel(frame, self.schema)

    def subset(self, rows: np.ndarray) -> Panel:
        return Panel(self.frame.iloc[rows], self.schema)
