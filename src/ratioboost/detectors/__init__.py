"""Detectors that can be compared in a benchmark."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .agx import AGX
from .base import ColumnDetector, Detector
from .generic import (
    AdditiveStumps,
    BalancedLogit,
    LightGBM,
    NeuralNetwork,
    RandomForest,
    RUSBoost,
    WinsorizedLogit,
    XGBoost,
)
from .ratioboost import RatioBoostDetector
from .trace import TRACE

REGISTRY: dict[str, Callable[..., Detector]] = {
    "ratioboost": RatioBoostDetector,
    "lightgbm": LightGBM,
    "xgboost": XGBoost,
    "rusboost": RUSBoost,
    "random_forest": RandomForest,
    "additive_stumps": AdditiveStumps,
    "neural_network": NeuralNetwork,
    "logit": WinsorizedLogit,
    "balanced_logit": BalancedLogit,
    "agx": AGX,
    "trace": TRACE,
}


def register(name: str, factory: Callable[..., Detector]) -> None:
    """Make a custom detector available to configuration files."""
    if name in REGISTRY:
        raise ValueError(f"detector {name!r} is already registered")
    REGISTRY[name] = factory


def make_detector(name: str, **params: Any) -> Detector:
    try:
        factory = REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown detector {name!r}; available: {sorted(REGISTRY)}") from None
    return factory(**params)


__all__ = [
    "AGX",
    "REGISTRY",
    "TRACE",
    "AdditiveStumps",
    "BalancedLogit",
    "ColumnDetector",
    "Detector",
    "LightGBM",
    "NeuralNetwork",
    "RUSBoost",
    "RandomForest",
    "RatioBoostDetector",
    "WinsorizedLogit",
    "XGBoost",
    "make_detector",
    "register",
]
