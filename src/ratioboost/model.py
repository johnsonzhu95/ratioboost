"""The RatioBoost estimator."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata

from .explain import Explanation
from .panel import Panel
from .representation import VIEWS, RatioRepresentation

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 50,
    "feature_fraction": 0.3,
    "bagging_fraction": 0.5,
    "bagging_freq": 1,
    "lambda_l2": 10,
    "max_bin": 63,
    "num_threads": 1,
    "verbose": -1,
}


class RatioBoost:
    """Gradient-boosted trees on a scale-free ratio representation.

    Several ensembles that differ only in their random seed are trained, and their scores are
    combined by averaging normalised ranks within each period. The averaged rank is the quantity
    that matters when a fixed share of a cross-section can be inspected.

    Parameters
    ----------
    n_ensembles
        Number of seeds.
    n_rounds
        Trees per ensemble.
    params
        LightGBM parameters that override :data:`DEFAULT_PARAMS`.
    views, anchor, include_raw
        Passed to :class:`RatioRepresentation`.
    random_state
        First seed; ensemble ``i`` uses ``random_state + i``.
    n_jobs
        Ensembles trained in parallel. Each booster is single-threaded by default, which keeps
        results independent of the number of cores.
    """

    def __init__(
        self,
        n_ensembles: int = 5,
        n_rounds: int = 200,
        params: Mapping[str, Any] | None = None,
        views: Sequence[str] = VIEWS,
        anchor: str | None = None,
        include_raw: bool = False,
        random_state: int = 0,
        n_jobs: int = 1,
    ) -> None:
        self.n_ensembles = n_ensembles
        self.n_rounds = n_rounds
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.representation = RatioRepresentation(views, anchor, include_raw)
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(
        self, panel: Panel, rows: np.ndarray | None = None, y: np.ndarray | None = None
    ) -> RatioBoost:
        """Train on the given rows.

        ``rows`` defaults to all labelled rows. ``y`` overrides the labels of the panel, which is
        how split objects pass labels that were adjusted for information available at the time.
        """
        labels = panel.labels if y is None else None
        if rows is None:
            rows = np.flatnonzero(~np.isnan(panel.labels))
        rows = np.asarray(rows)
        target = labels[rows] if y is None else np.asarray(y, dtype=np.float64)
        if len(target) != len(rows):
            raise ValueError("y and rows must have the same length")
        if np.isnan(target).any() or not np.isin(target, (0, 1)).all():
            raise ValueError("training labels must be 0 or 1")
        if len(np.unique(target)) < 2:
            raise ValueError("training rows must contain both classes")
        self.representation.fit(panel)
        X = self.representation.transform(panel, rows)
        seeds = [self.random_state + i for i in range(self.n_ensembles)]
        self.boosters_ = Parallel(self.n_jobs)(
            delayed(train_booster)(X, target, seed, self.n_rounds, self.params) for seed in seeds
        )
        return self

    def member_scores(self, panel: Panel, rows: np.ndarray) -> np.ndarray:
        """Predicted probabilities of the individual ensembles, shape (members, rows)."""
        self._check_fitted()
        X = self.representation.transform(panel, rows)
        return np.stack([b.predict(X) for b in self.boosters_])

    def score(self, panel: Panel, rows: np.ndarray | None = None) -> np.ndarray:
        """Average within-period rank of the given rows in (0, 1]; larger means riskier.

        Ranks are computed among the given rows, so pass complete cross-sections.
        """
        rows = np.arange(len(panel)) if rows is None else np.asarray(rows)
        return rank_average(self.member_scores(panel, rows), panel.time[rows])

    def predict_proba(self, panel: Panel, rows: np.ndarray | None = None) -> np.ndarray:
        """Average predicted probability of the ensembles."""
        rows = np.arange(len(panel)) if rows is None else np.asarray(rows)
        return self.member_scores(panel, rows).mean(axis=0)

    def shortlist(self, panel: Panel, period: int, budget: float = 0.01) -> np.ndarray:
        """Rows of one period to inspect under a budget (share of the cross-section), best first."""
        rows = panel.rows(period)
        size = max(1, round(len(rows) * budget))
        return rows[np.argsort(-self.score(panel, rows), kind="mergesort")[:size]]

    def explain(
        self, panel: Panel, rows: np.ndarray, members: Sequence[int] | None = None
    ) -> Explanation:
        """TreeSHAP attributions averaged over the ensembles (or over selected members)."""
        self._check_fitted()
        rows = np.asarray(rows)
        X = self.representation.transform(panel, rows)
        chosen = self.boosters_ if members is None else [self.boosters_[i] for i in members]
        raw = np.mean([b.predict(X, pred_contrib=True) for b in chosen], axis=0)
        schema = self.representation.schema_
        return Explanation(
            contributions=raw[:, :-1],
            baseline=raw[:, -1],
            inputs=X,
            features=self.representation.features_,
            item_names=schema.items,
            groups=dict(schema.groups),
            rows=rows,
        )

    def save(self, directory: str | Path) -> None:
        """Write the model as plain LightGBM text files plus a JSON description."""
        self._check_fitted()
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        for i, booster in enumerate(self.boosters_):
            booster.save_model(str(path / f"ensemble_{i}.txt"))
        state = {
            "format": 1,
            "n_rounds": self.n_rounds,
            "random_state": self.random_state,
            "params": self.params,
            "representation": self.representation.to_dict(),
            "members": len(self.boosters_),
        }
        (path / "model.json").write_text(json.dumps(state, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> RatioBoost:
        path = Path(directory)
        state = json.loads((path / "model.json").read_text(encoding="utf-8"))
        out = cls(
            n_ensembles=state["members"],
            n_rounds=state["n_rounds"],
            params=state["params"],
            random_state=state["random_state"],
        )
        out.representation = RatioRepresentation.from_dict(state["representation"])
        files = [path / f"ensemble_{i}.txt" for i in range(state["members"])]
        out.boosters_ = [lgb.Booster(model_file=str(f)) for f in files]
        return out

    def _check_fitted(self) -> None:
        if not hasattr(self, "boosters_"):
            raise RuntimeError("call fit() first")


def train_booster(
    X: np.ndarray, y: np.ndarray, seed: int, n_rounds: int, params: Mapping[str, Any]
) -> lgb.Booster:
    settings = {**params, "seed": seed}
    data_params = {"verbose": -1, **({"max_bin": params["max_bin"]} if "max_bin" in params else {})}
    return lgb.train(settings, lgb.Dataset(X, y, params=data_params), n_rounds)


def rank_average(scores: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Mean over members of the normalised rank within each period."""
    out = np.empty(scores.shape[1])
    for period in np.unique(periods):
        inside = np.flatnonzero(periods == period)
        out[inside] = np.mean([rankdata(s[inside]) / len(inside) for s in scores], axis=0)
    return out
