"""Checks that a trained detector has to pass before its explanations are relied upon."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .detectors.base import Detector
from .metrics import evaluate
from .model import RatioBoost
from .panel import Panel
from .splits import Split


def rescaling_audit(
    detector: Detector,
    panel: Panel,
    split: Split,
    factors: Sequence[float] = (0.5, 2.0, 1000.0),
    include_previous: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """Change the monetary unit of the test period and score it with the unchanged model.

    With ``include_previous=True`` the comparative figures of the previous period are restated in
    the new unit as well, as happens when a filer switches from millions to thousands.
    """
    inputs = detector.build_inputs(panel, seed)
    model = detector.fit(inputs[split.train], split.y_train, seed)
    original = detector.score(model, inputs[split.test])
    del inputs
    step = panel.schema.time_step
    local = panel.subset(panel.rows([split.period, split.period - step]))
    current = local.rows(split.period)
    keep = np.isin(panel.rows(split.period), split.test)
    before = evaluate(split.y_test, original)["auc"]
    table = []
    for factor in factors:
        scope = None if include_previous else current
        changed = detector.build_inputs(local.rescaled(factor, scope), seed, refit=False)
        scores = detector.score(model, changed[current][keep])
        table.append(
            {
                "period": split.period,
                "factor": factor,
                "auc_original": before,
                "auc_rescaled": evaluate(split.y_test, scores)["auc"],
                "rank_correlation": spearmanr(scores, original).statistic,
                "max_change": float(np.abs(scores - original).max()),
            }
        )
    return pd.DataFrame(table)


def stability_audit(importance: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Agreement of global importances between consecutive models.

    ``importance`` has one row per model (in time order) and one column per explained unit.
    """
    table = []
    values = importance.to_numpy()
    for i in range(len(values) - 1):
        a, b = (set(np.argsort(-v)[:top]) for v in values[i : i + 2])
        table.append(
            {
                "from": importance.index[i],
                "to": importance.index[i + 1],
                "spearman": spearmanr(values[i], values[i + 1]).statistic,
                "top_overlap": len(a & b) / len(a | b),
            }
        )
    return pd.DataFrame(table)


def deletion_audit(
    model: RatioBoost,
    panel: Panel,
    rows: np.ndarray,
    y: np.ndarray,
    counts: Sequence[int] = (0, 5, 10, 20, 50, 100, 200),
    member: int = 0,
    n_random: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Accuracy after masking the most important features versus random ones.

    Attributions are faithful if masking the features they rank highest hurts clearly more than
    masking the same number of randomly chosen features.
    """
    explanation = model.explain(panel, rows, members=[member])
    X, booster = explanation.inputs, model.boosters_[member]
    order = np.argsort(-np.abs(explanation.contributions).mean(axis=0))
    rng = np.random.default_rng(seed)

    def masked(columns: np.ndarray) -> dict[str, float]:
        changed = X.copy()
        changed[:, columns] = np.nan
        return evaluate(y, booster.predict(changed))

    table = []
    for count in counts:
        ranked = masked(order[:count])
        random = [masked(rng.choice(X.shape[1], count, replace=False)) for _ in range(n_random)]
        table.append(
            {
                "masked": count,
                "auc_ranked": ranked["auc"],
                "auc_random": np.mean([r["auc"] for r in random]),
                "ap_ranked": ranked["ap"],
                "ap_random": np.mean([r["ap"] for r in random]),
            }
        )
    return pd.DataFrame(table)
