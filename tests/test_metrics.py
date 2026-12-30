import numpy as np
import pytest
from sklearn.metrics import ndcg_score, roc_auc_score

from ratioboost.inference import paired_bootstrap
from ratioboost.metrics import auc, evaluate, ndcg_at, precision_at, sensitivity_at


@pytest.fixture
def sample(rng):
    y = (rng.random(1000) < 0.03).astype(int)
    return y, rng.normal(size=1000) + 1.5 * y


def test_against_scikit_learn(sample):
    y, s = sample
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert auc(y, np.round(s)) == pytest.approx(roc_auc_score(y, np.round(s)))
    assert ndcg_at(y, s, 0.05) == pytest.approx(ndcg_score([y], [s], k=50))


def test_budget_metrics_by_hand():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.arange(10, 0, -1.0)
    assert precision_at(y, s, 0.3) == pytest.approx(2 / 3)
    assert sensitivity_at(y, s, 0.3) == pytest.approx(2 / 3)
    assert ndcg_at(y, s, 0.1) == 1.0


def test_period_without_events():
    values = evaluate(np.zeros(50, dtype=int), np.arange(50.0))
    assert np.isnan(values["auc"])
    assert values["ndcg"] == values["ap"] == 0.0


def test_bootstrap_detects_a_better_detector(sample, rng):
    y, s = sample
    table = paired_bootstrap(
        {1: y}, {1: s}, {"noise": {1: rng.normal(size=len(y))}, "same": {1: s}}, n_boot=100
    ).set_index(["detector", "metric"])
    assert table.loc[("noise", "auc"), "ci_low"] > 0
    assert table.loc[("same", "auc"), "difference"] == 0
