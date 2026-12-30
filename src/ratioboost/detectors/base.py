"""Interface shared by all detectors of a benchmark."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from ..panel import Panel


class Detector(ABC):
    """A scoring rule that can be trained and evaluated out of time.

    ``build_inputs`` turns a panel into one design matrix whose rows match the panel. It must not
    use labels, because it is computed once for all splits. ``fit`` and ``score`` only see rows
    of that matrix.
    """

    #: Deterministic detectors are trained once, others once per seed.
    stochastic: bool = True
    #: Whether ``build_inputs`` depends on the seed (e.g. through cross-fitting folds).
    seeded_inputs: bool = False

    @abstractmethod
    def build_inputs(self, panel: Panel, seed: int = 0, refit: bool = True) -> np.ndarray:
        """Label-free design matrix.

        ``refit=False`` reuses statistics learned on an earlier panel, which is needed when a
        small part of the data is transformed again.
        """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        """Train on rows of the design matrix and return the fitted model."""

    @abstractmethod
    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        """Scores for rows of the design matrix; larger means riskier."""

    def global_importance(
        self, models: list[Any], panel: Panel, train: np.ndarray, test: np.ndarray
    ) -> pd.Series:
        """Mean absolute attribution per explained unit, for detectors that support it."""
        raise NotImplementedError(f"{type(self).__name__} does not provide attributions")


class ColumnDetector(Detector):
    """Base class for detectors that read declared columns of the panel."""

    def __init__(self, inputs: str = "raw") -> None:
        if inputs not in ("raw", "ratios", "raw+ratios"):
            raise ValueError("inputs must be 'raw', 'ratios' or 'raw+ratios'")
        self.inputs = inputs

    def columns(self, panel: Panel) -> tuple[str, ...]:
        parts = {"raw": panel.schema.raw, "ratios": panel.schema.ratios}
        names = tuple(c for part in self.inputs.split("+") for c in parts[part])
        if not names:
            raise ValueError(f"the schema declares no columns for inputs={self.inputs!r}")
        return names

    def build_inputs(self, panel: Panel, seed: int = 0, refit: bool = True) -> np.ndarray:
        return panel.matrix(self.columns(panel), np.float32)
