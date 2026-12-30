"""TRACE: cross-fitted tax-consistency residuals in a multi-view ensemble.

Re-implementation of Chen, Zhang and Han, "Explainable identification of tax-related financial
reporting anomalies in U.S. public companies", https://doi.org/10.61784/wjebr4125.

Four tax quantities are compared with what economically similar firms of the same year report. The
expectation and its dispersion come from gradient-boosted median regressions that are cross-fitted
within the year, so no firm influences its own expectation. The standardised residuals join a
dollar view and a within-year rank view of the 28 raw items.

Definitions that the paper leaves to the implementation: the lower bound of the dispersion is
``floor`` times the normal-consistent median absolute deviation of the target in that year;
undefined conditioning variables are set to -99; undefined residuals are missing values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from ..panel import Panel
from .base import Detector

LAGGED = ("at", "txt", "txp", "ib", "sale")
FUNDAMENTALS = tuple(
    """
    pretax/at loss log_at lt/at sale/at ppegt/at che/at xint/at dp/at re/at rect/at
    invt/at sales_growth log_mv
    """.split()
)
CONDITIONING = (
    *FUNDAMENTALS,
    "change_pretax",
    "txp/at",
    "txt/at",
    "txt/at_previous",
    "txp/at_previous",
)
TARGETS = {
    "txt": (*FUNDAMENTALS, "txp/at", "txt/at_previous"),
    "txp": (*FUNDAMENTALS, "txt/at", "txp/at_previous"),
    "change_txp": (*FUNDAMENTALS, "change_pretax", "txt/at", "txp/at_previous"),
    "change_txt": (*FUNDAMENTALS, "change_pretax", "txp/at", "txt/at_previous"),
}
TARGET_COLUMNS = [np.array([CONDITIONING.index(c) for c in cols]) for cols in TARGETS.values()]
UNDEFINED = -99.0
MAD_TO_SD = 1.4826
CLIP = 10.0
EXPECTATION_PARAMS = {
    "objective": "regression_l1",
    "num_leaves": 15,
    "learning_rate": 0.05,
    "min_child_samples": 40,
    "num_threads": 1,
    "verbose": -1,
}


@dataclass
class YearResiduals:
    """Residuals of one cross-section and the models that produced them."""

    residuals: np.ndarray
    folds: np.ndarray
    floors: np.ndarray
    medians: dict[tuple[int, int], lgb.Booster]
    deviations: dict[tuple[int, int], lgb.Booster]


class TRACE(Detector):
    seeded_inputs = True

    def __init__(
        self,
        n_folds: int = 5,
        floor: float = 0.5,
        negative_fraction: float = 0.05,
        n_rounds: int = 200,
        n_explained: int = 500,
        n_peers: int = 20,
        n_jobs: int = -1,
    ) -> None:
        self.n_folds = n_folds
        self.floor = floor
        self.n_rounds = n_rounds
        self.n_explained = n_explained
        self.n_peers = n_peers
        self.n_jobs = n_jobs
        self.params = {
            "objective": "binary",
            "num_leaves": 15,
            "learning_rate": 0.05,
            "feature_fraction": 0.7,
            "lambda_l2": 1.0,
            "bagging_freq": 1,
            "pos_bagging_fraction": 1.0,
            "neg_bagging_fraction": negative_fraction,
            "num_threads": 1,
            "verbose": -1,
        }

    def build_inputs(self, panel: Panel, seed: int = 0, refit: bool = True) -> np.ndarray:
        """Columns: raw items, their within-period ranks, four residuals."""
        raw = panel.matrix(panel.schema.raw)
        base = primitives(panel)
        periods = panel.periods
        years = Parallel(self.n_jobs)(
            delayed(_residuals_only)(
                base[panel.time == t],
                panel.schema.raw,
                cross_section_seed(seed, t),
                self.n_folds,
                self.floor,
            )
            for t in periods
        )
        ranks, residuals = np.empty_like(raw), np.empty((len(panel), len(TARGETS)))
        for period, values in zip(periods, years, strict=True):
            inside = panel.time == period
            residuals[inside] = values
            ranks[inside] = midranks(raw[inside])
        return np.hstack([raw, ranks, residuals])

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> list[lgb.Booster]:
        members = []
        for i, view in enumerate(self._views(X)):
            data = lgb.Dataset(view, y, params={"verbose": -1})
            members.append(lgb.train({**self.params, "seed": 10 * seed + i}, data, self.n_rounds))
        return members

    def score(self, model: list[lgb.Booster], X: np.ndarray) -> np.ndarray:
        views = self._views(X)
        return np.mean(
            [m.predict(v, raw_score=True) for m, v in zip(model, views, strict=True)], axis=0
        )

    @staticmethod
    def _views(X: np.ndarray) -> list[np.ndarray]:
        n_raw = (X.shape[1] - len(TARGETS)) // 2
        residuals = X[:, 2 * n_raw :]
        dollars = np.hstack([X[:, :n_raw], residuals])
        ranks = np.hstack([X[:, n_raw : 2 * n_raw], residuals])
        return [dollars, dollars, ranks, ranks]

    def global_importance(
        self, models: list[Any], panel: Panel, train: np.ndarray, test: np.ndarray
    ) -> pd.Series:
        """Mean absolute propagated attribution over a random sample of the cross-section."""
        from .propagation import PropagatedExplainer

        period = int(panel.time[test[0]])
        explainer = PropagatedExplainer(self, models[0], panel, period, seed=0)
        rng = np.random.default_rng(period)
        n = explainer.n_rows
        rows = rng.choice(n, min(self.n_explained, n), replace=False)
        values = [
            explainer.explain(i, rng.choice(n, min(self.n_peers, n), replace=False)) for i in rows
        ]
        return pd.Series(np.abs(values).mean(axis=0), index=explainer.primitive_names)


def cross_section_seed(seed: int, period: int) -> int:
    return seed * 10_000 + int(period)


def primitives(panel: Panel) -> np.ndarray:
    """Raw items followed by the five lagged items that the residuals depend on."""
    raw = panel.matrix(panel.schema.raw)
    lagged = np.column_stack([panel.lag(panel.item(c)) for c in LAGGED])
    return np.hstack([raw, lagged])


def derived_quantities(base: np.ndarray, raw: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Targets and conditioning variables as deterministic functions of the primitives."""
    now = {c: base[:, i] for i, c in enumerate(raw)}
    before = {c: base[:, len(raw) + i] for i, c in enumerate(LAGGED)}
    with np.errstate(all="ignore"):
        at = np.where(now["at"] > 0, now["at"], np.nan)
        at_before = np.where(before["at"] > 0, before["at"], np.nan)
        average = (at + at_before) / 2
        pretax = now["ib"] + now["txt"]
        value = now["csho"] * now["prcc_f"]
        sale_before = np.where(before["sale"] > 0, before["sale"], np.nan)
        targets = np.column_stack(
            [
                now["txt"] / at,
                now["txp"] / at,
                (now["txp"] - before["txp"]) / average,
                (now["txt"] - before["txt"]) / average,
            ]
        )
        conditioning = {
            "pretax/at": pretax / at,
            "loss": (pretax < 0).astype(float),
            "log_at": np.log(at),
            "sales_growth": now["sale"] / sale_before - 1,
            "log_mv": np.log(np.where(value > 0, value, np.nan)),
            "change_pretax": (pretax - before["ib"] - before["txt"]) / average,
            "txt/at_previous": before["txt"] / at_before,
            "txp/at_previous": before["txp"] / at_before,
        }
        for name in CONDITIONING:
            if name not in conditioning:
                conditioning[name] = now[name.split("/")[0]] / at
    X = np.column_stack([conditioning[c] for c in CONDITIONING])
    return targets, np.where(np.isfinite(X), X, UNDEFINED)


def residuals_of_year(
    base: np.ndarray, raw: tuple[str, ...], seed: int, n_folds: int, floor: float
) -> YearResiduals:
    """Cross-fitted, standardised residuals of the four tax targets for one cross-section."""
    targets, conditioning = derived_quantities(base, raw)
    n = len(base)
    folds = np.random.default_rng(seed).permutation(n) % n_folds
    params = {**EXPECTATION_PARAMS, "seed": seed}
    residuals, floors = np.full((n, len(TARGETS)), np.nan), np.zeros(len(TARGETS))
    medians: dict[tuple[int, int], lgb.Booster] = {}
    deviations: dict[tuple[int, int], lgb.Booster] = {}

    def cross_fit(
        X: np.ndarray, y: np.ndarray, valid: np.ndarray, store: dict, k: int
    ) -> np.ndarray:
        out = np.full(n, np.nan)
        for fold in range(n_folds):
            inside, outside = valid & (folds == fold), valid & (folds != fold)
            data = lgb.Dataset(X[outside], y[outside], params={"verbose": -1})
            store[k, fold] = lgb.train(params, data, 150)
            out[inside] = store[k, fold].predict(X[inside])
        return out

    for k, columns in enumerate(TARGET_COLUMNS):
        X, y = conditioning[:, columns], targets[:, k]
        valid = np.isfinite(y)
        if valid.sum() < 2 * n_folds:
            continue
        expected = cross_fit(X, y, valid, medians, k)
        spread = MAD_TO_SD * cross_fit(X, np.abs(y - expected), valid, deviations, k)
        centre = np.median(y[valid])
        overall = MAD_TO_SD * np.median(np.abs(y[valid] - centre)) or y[valid].std()
        floors[k] = max(floor * overall, 1e-9)
        residuals[:, k] = standardise(y, expected, spread, floors[k])
    return YearResiduals(residuals, folds, floors, medians, deviations)


def standardise(y: Any, expected: Any, spread: Any, floor: float) -> Any:
    return np.clip((y - expected) / np.maximum(spread, floor), -CLIP, CLIP)


def midranks(values: np.ndarray) -> np.ndarray:
    """Column-wise empirical distribution function with mid-ranks for ties."""
    out = np.empty_like(values)
    n = len(values)
    for j in range(values.shape[1]):
        ordered = np.sort(values[:, j])
        below = np.searchsorted(ordered, values[:, j], "left")
        upto = np.searchsorted(ordered, values[:, j], "right")
        out[:, j] = (below + upto + 1) / (2 * n)
    return out


def _residuals_only(
    base: np.ndarray, raw: tuple[str, ...], seed: int, n_folds: int, floor: float
) -> np.ndarray:
    return residuals_of_year(base, raw, seed, n_folds, floor).residuals
