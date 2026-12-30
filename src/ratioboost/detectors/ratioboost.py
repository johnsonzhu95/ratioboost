"""RatioBoost as a benchmark detector."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..explain import attribution_map
from ..model import DEFAULT_PARAMS, train_booster
from ..panel import Panel
from ..representation import VIEWS, RatioRepresentation
from .base import Detector


class RatioBoostDetector(Detector):
    def __init__(
        self,
        views: Sequence[str] = VIEWS,
        anchor: str | None = None,
        include_raw: bool = False,
        n_rounds: int = 200,
        attribution: str = "item",
        **params: Any,
    ) -> None:
        self.representation = RatioRepresentation(views, anchor, include_raw)
        self.n_rounds = n_rounds
        self.attribution = attribution
        self.params = {**DEFAULT_PARAMS, **params}

    def build_inputs(self, panel: Panel, seed: int = 0, refit: bool = True) -> np.ndarray:
        if refit:
            self.representation.fit(panel)
        return self.representation.transform(panel)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        return train_booster(X, y, seed, self.n_rounds, self.params)

    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        return model.predict(X)

    def global_importance(
        self, models: list[Any], panel: Panel, train: np.ndarray, test: np.ndarray
    ) -> pd.Series:
        X = self.representation.transform(panel, test)
        phi = np.mean([m.predict(X, pred_contrib=True)[:, :-1] for m in models], axis=0)
        names = self.representation.feature_names
        if self.attribution == "item":
            names = panel.schema.items
            phi = phi @ attribution_map(self.representation.features_, names)
        return pd.Series(np.abs(phi).mean(axis=0), index=list(names))
