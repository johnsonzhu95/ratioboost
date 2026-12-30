"""Paired bootstrap comparison of detectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from .metrics import evaluate

Scores = Mapping[int, np.ndarray]


def paired_bootstrap(
    labels: Scores,
    reference: Scores,
    others: Mapping[str, Scores],
    metrics: Sequence[str] = ("auc", "ap", "ndcg"),
    budget: float = 0.01,
    n_boot: int = 1000,
    seed: int = 7,
) -> pd.DataFrame:
    """Difference in period-averaged metrics between a reference and other detectors.

    Events and non-events are resampled separately within each period, and all detectors are
    evaluated on the same resamples. ``p`` is the one-sided share of resamples in which the
    reference is not better; it is not adjusted for multiple comparisons.
    """
    periods = list(labels)
    rng = np.random.default_rng(seed)
    strata = {t: (np.flatnonzero(labels[t] == 1), np.flatnonzero(labels[t] == 0)) for t in periods}
    draws = [
        {t: np.concatenate([rng.choice(s, len(s)) for s in strata[t]]) for t in periods}
        for _ in range(n_boot)
    ]

    def replicate(scores: Scores) -> np.ndarray:
        out = np.empty((n_boot, len(metrics)))
        for b, draw in enumerate(draws):
            values = [evaluate(labels[t][draw[t]], scores[t][draw[t]], budget) for t in periods]
            out[b] = [np.mean([v[m] for v in values]) for m in metrics]
        return out

    base = replicate(reference)
    table = []
    for name, scores in others.items():
        delta = base - replicate(scores)
        for j, metric in enumerate(metrics):
            low, high = np.percentile(delta[:, j], [2.5, 97.5])
            table.append(
                {
                    "detector": name,
                    "metric": metric,
                    "difference": delta[:, j].mean(),
                    "ci_low": low,
                    "ci_high": high,
                    "p": float((delta[:, j] <= 0).mean()),
                }
            )
    return pd.DataFrame(table)
