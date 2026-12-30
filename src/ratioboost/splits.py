"""Out-of-time evaluation splits."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .panel import Panel


@dataclass(frozen=True)
class Split:
    """Training rows with adjusted labels and the rows of one test period."""

    period: int
    train: np.ndarray
    y_train: np.ndarray
    test: np.ndarray
    y_test: np.ndarray


class RollingOrigin:
    """Expanding or sliding training window with a reporting gap.

    For test period ``t`` the training window ends at ``t - gap``. Labels become known with a
    delay, so an event that is still running in the test period must not be visible in training:
    training rows whose case also occurs in the test period are relabelled as negative
    (``case_policy="relabel"``), removed (``"drop"``) or left untouched (``"keep"``).
    """

    def __init__(
        self,
        periods: Sequence[int],
        train_start: int,
        gap: int = 2,
        window: int | None = None,
        case_policy: str = "relabel",
    ) -> None:
        if case_policy not in ("relabel", "drop", "keep"):
            raise ValueError("case_policy must be 'relabel', 'drop' or 'keep'")
        if gap < 1:
            raise ValueError("gap must be at least one period")
        self.periods = list(periods)
        self.train_start = train_start
        self.gap = gap
        self.window = window
        self.case_policy = case_policy

    def split(self, panel: Panel) -> Iterator[Split]:
        labels, cases, time = panel.labels, panel.cases, panel.time
        known = ~np.isnan(labels)
        for period in self.periods:
            last = period - self.gap
            first = self.train_start
            if self.window is not None:
                first = max(first, last - self.window + 1)
            train = np.flatnonzero(known & (time >= first) & (time <= last))
            test = np.flatnonzero(known & (time == period))
            if len(train) == 0 or len(test) == 0:
                raise ValueError(f"empty training or test set for period {period}")
            y = labels[train].copy()
            if cases is not None and self.case_policy != "keep":
                running = np.unique(cases[test[labels[test] == 1]])
                affected = np.isin(cases[train], running[running >= 0])
                if self.case_policy == "drop":
                    train, y = train[~affected], y[~affected]
                else:
                    y[affected] = 0
            yield Split(period, train, y.astype(int), test, labels[test].astype(int))


class TrainOnce:
    """One training window scored on several later periods without retraining."""

    def __init__(self, periods: Sequence[int], train_start: int, train_end: int) -> None:
        if min(periods) <= train_end:
            raise ValueError("test periods must follow the training window")
        self.periods = list(periods)
        self.train_start = train_start
        self.train_end = train_end

    def split(self, panel: Panel) -> Iterator[Split]:
        labels, time = panel.labels, panel.time
        known = ~np.isnan(labels)
        train = np.flatnonzero(known & (time >= self.train_start) & (time <= self.train_end))
        y = labels[train].astype(int)
        for period in self.periods:
            test = np.flatnonzero(known & (time == period))
            if len(test) == 0:
                raise ValueError(f"empty test set for period {period}")
            yield Split(period, train, y, test, labels[test].astype(int))


def make_splitter(config: Mapping[str, Any]) -> RollingOrigin | TrainOnce:
    options = dict(config)
    kind = options.pop("kind", "rolling")
    try:
        cls = {"rolling": RollingOrigin, "train_once": TrainOnce}[kind]
    except KeyError:
        raise ValueError(f"unknown split kind {kind!r}") from None
    return cls(**options)
