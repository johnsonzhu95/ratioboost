"""Ranking metrics for rare events under an inspection budget."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

METRICS = ("auc", "ndcg", "sensitivity", "precision", "ap")


def top_k(scores: np.ndarray, budget: float) -> np.ndarray:
    """Positions of the highest scores; ``budget`` is a share of the cross-section."""
    size = max(1, round(len(scores) * budget))
    return np.argsort(-scores, kind="mergesort")[:size]


def auc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y)
    positives = int(y.sum())
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = rankdata(scores)[y == 1].sum()
    return float((ranks - positives * (positives + 1) / 2) / (positives * negatives))


def ndcg_at(y: np.ndarray, scores: np.ndarray, budget: float = 0.01) -> float:
    """Normalised discounted cumulative gain of the inspected rows."""
    gains = np.asarray(y)[top_k(scores, budget)]
    discount = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    best = discount[: min(len(gains), int(np.sum(y)))].sum()
    return float((gains * discount).sum() / best) if best > 0 else 0.0


def sensitivity_at(y: np.ndarray, scores: np.ndarray, budget: float = 0.01) -> float:
    """Share of all events that are among the inspected rows."""
    return float(np.asarray(y)[top_k(scores, budget)].sum() / max(np.sum(y), 1))


def precision_at(y: np.ndarray, scores: np.ndarray, budget: float = 0.01) -> float:
    """Share of the inspected rows that are events."""
    return float(np.asarray(y)[top_k(scores, budget)].mean())


def evaluate(y: np.ndarray, scores: np.ndarray, budget: float = 0.01) -> dict[str, float]:
    return {
        "auc": auc(y, scores),
        "ndcg": ndcg_at(y, scores, budget),
        "sensitivity": sensitivity_at(y, scores, budget),
        "precision": precision_at(y, scores, budget),
        "ap": float(average_precision_score(y, scores)) if np.sum(y) else 0.0,
    }
