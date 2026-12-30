"""Standard classifiers on raw items and precomputed ratios."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from ..model import DEFAULT_PARAMS, train_booster
from ..panel import Panel
from .base import ColumnDetector


class _Classifier(ColumnDetector):
    """Adapter for scikit-learn style classifiers."""

    def __init__(self, inputs: str = "raw", **options: Any) -> None:
        super().__init__(inputs)
        self.options = options

    def estimator(self, seed: int) -> Any:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        return self.estimator(seed).fit(X, y)

    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        return model.predict_proba(X)[:, 1]


def _to_normal(seed: int) -> list[Any]:
    quantiles = QuantileTransformer(
        n_quantiles=200, output_distribution="normal", random_state=seed
    )
    return [SimpleImputer(strategy="median"), quantiles]


class WinsorizedLogit(_Classifier):
    """Logistic regression on inputs winsorised at the 1st and 99th training percentiles."""

    stochastic = False

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        low, high = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0)
        clip = FunctionTransformer(np.clip, kw_args={"a_min": low, "a_max": high})
        options = {"max_iter": 2000, **self.options}
        steps = [clip, SimpleImputer(strategy="median"), StandardScaler()]
        return make_pipeline(*steps, LogisticRegression(**options)).fit(X, y)


class BalancedLogit(_Classifier):
    """Class-balanced logistic regression after a quantile-normal transform."""

    stochastic = False

    def estimator(self, seed: int) -> Any:
        options = {"max_iter": 2000, "class_weight": "balanced", **self.options}
        return make_pipeline(*_to_normal(seed), LogisticRegression(**options))


class RUSBoost(_Classifier):
    """Boosted trees with random undersampling, configured as in Bao et al. (2020)."""

    def estimator(self, seed: int) -> Any:
        from imblearn.ensemble import RUSBoostClassifier

        options = {"n_estimators": 300, "learning_rate": 0.1, "min_samples_leaf": 5, **self.options}
        tree = DecisionTreeClassifier(min_samples_leaf=options.pop("min_samples_leaf"))
        return RUSBoostClassifier(estimator=tree, random_state=seed, **options)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        return super().fit(np.nan_to_num(X), y, seed)

    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        return super().score(model, np.nan_to_num(X))


class RandomForest(_Classifier):
    def estimator(self, seed: int) -> Any:
        options = {
            "n_estimators": 150,
            "min_samples_leaf": 10,
            "max_samples": 0.3,
            "class_weight": "balanced_subsample",
            **self.options,
        }
        return RandomForestClassifier(random_state=seed, n_jobs=1, **options)

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        return super().fit(np.nan_to_num(X), y, seed)

    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        return super().score(model, np.nan_to_num(X))


class XGBoost(_Classifier):
    def estimator(self, seed: int) -> Any:
        from xgboost import XGBClassifier

        options = {
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.5,
            "colsample_bytree": 0.5,
            "reg_lambda": 10,
            "tree_method": "hist",
            "max_bin": 63,
            "eval_metric": "logloss",
            **self.options,
        }
        return XGBClassifier(random_state=seed, n_jobs=1, **options)


class NeuralNetwork(_Classifier):
    """Two-layer perceptron with replicated events."""

    def __init__(self, inputs: str = "raw", replicate: int = 20, **options: Any) -> None:
        super().__init__(inputs, **options)
        self.replicate = replicate

    def estimator(self, seed: int) -> Any:
        options = {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "max_iter": 60, **self.options}
        return make_pipeline(*_to_normal(seed), MLPClassifier(random_state=seed, **options))

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        extra = np.repeat(np.flatnonzero(y == 1), self.replicate)
        rows = np.concatenate([np.arange(len(y)), extra])
        return super().fit(X[rows], y[rows], seed)


class LightGBM(ColumnDetector):
    """Same learner and settings as RatioBoost, on declared columns."""

    def __init__(self, inputs: str = "raw", n_rounds: int = 200, **params: Any) -> None:
        super().__init__(inputs)
        self.n_rounds = n_rounds
        self.params = {**DEFAULT_PARAMS, **params}

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> Any:
        return train_booster(X, y, seed, self.n_rounds, self.params)

    def score(self, model: Any, X: np.ndarray) -> np.ndarray:
        return model.predict(X)

    def global_importance(
        self, models: list[Any], panel: Panel, train: np.ndarray, test: np.ndarray
    ) -> pd.Series:
        X = self.build_inputs(panel)[test]
        phi = np.mean([m.predict(X, pred_contrib=True)[:, :-1] for m in models], axis=0)
        return pd.Series(np.abs(phi).mean(axis=0), index=list(self.columns(panel)))


class AdditiveStumps(LightGBM):
    """Boosted depth-one trees, i.e. an additive model with one shape function per input."""

    def __init__(self, inputs: str = "raw", n_rounds: int = 600, **params: Any) -> None:
        stumps = {"num_leaves": 2, "max_depth": 1, "learning_rate": 0.1, "feature_fraction": 0.8}
        super().__init__(inputs, n_rounds, **{**stumps, **params})
