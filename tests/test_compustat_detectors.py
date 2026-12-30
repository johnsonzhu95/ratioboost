"""AGX and TRACE on simulated data with the columns of the misstatement panel."""

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
import pytest

from ratioboost import Panel
from ratioboost.datasets.aaer import RAW, SCHEMA
from ratioboost.detectors.agx import AGX, CONCEPTS, FEATURES, accounting_features
from ratioboost.detectors.trace import TRACE, primitives, residuals_of_year


@pytest.fixture(scope="module")
def compustat():
    rng = np.random.default_rng(1)
    firms, years = 260, 5
    scale = np.exp(rng.normal(4, 1.5, (firms, 1, 1)))
    values = scale * np.exp(rng.normal(0, 0.5, (firms, years, len(RAW))))
    frame = pd.DataFrame(values.reshape(-1, len(RAW)), columns=list(RAW))
    for column in ("ni", "ib", "re", "ceq", "txt"):
        frame[column] *= rng.choice([-0.2, 1.0], len(frame), p=[0.3, 0.7])
    for column in SCHEMA.ratios:
        frame[column] = rng.normal(size=len(frame))
    frame["soft_assets"] = rng.uniform(0.05, 1, len(frame))
    frame["gvkey"] = np.repeat(np.arange(firms), years)
    frame["fyear"] = np.tile(np.arange(2000, 2000 + years), firms)
    frame["misstate"] = (rng.random(len(frame)) < 0.06).astype(int)
    frame["p_aaer"] = np.where(frame["misstate"] == 1, frame.index, np.nan)
    return Panel(frame, SCHEMA)


def test_agx_inputs(compustat):
    table = accounting_features(compustat)
    assert len(FEATURES) == len(set(FEATURES)) == 78
    assert set(FEATURES) <= set(table.columns)
    first_year = compustat.rows(2000)
    assert table.loc[first_year, "sgi"].isna().all()
    row = compustat.rows(2002)[0]
    now, before = compustat.frame.iloc[row], compustat.frame.iloc[row - 1]
    average = (now["at"] + before["at"]) / 2
    expected = (now["re"] - before["re"] - now["ni"]) / average
    assert table.loc[row, "clean_surplus"] == pytest.approx(expected)


def test_agx_structure(compustat):
    detector = AGX(n_bags=2, n_rounds=30)
    X = detector.build_inputs(compustat)
    model = detector.fit(X, compustat.labels.astype(int))
    concept = {f: c for c, members in CONCEPTS.items() for f in members}
    for booster in model:
        table = booster.trees_to_dataframe().dropna(subset=["split_feature"])
        index = table["split_feature"].str.replace("Column_", "").astype(int)
        used = index.map(lambda i: concept[FEATURES[i]]).groupby(table["tree_index"]).nunique()
        assert used.max() == 1
    parts = detector.concept_attributions(model, X, X)
    scores = detector.score(model, X)
    np.testing.assert_allclose(parts.sum(axis=1), scores - scores.mean(), atol=1e-6)
    raised = X.copy()
    raised[:, FEATURES.index("sgi")] += 0.5
    assert (detector.score(model, raised) >= scores - 1e-9).all()


def test_no_firm_influences_its_own_expectation(compustat):
    base = primitives(compustat)[compustat.time == 2003]
    before = residuals_of_year(base, SCHEMA.raw, 5, 5, 0.5)
    changed = base.copy()
    changed[7, RAW.index("txt")] *= 3
    after = residuals_of_year(changed, SCHEMA.raw, 5, 5, 0.5)
    fold = before.folds[7]
    x = np.zeros((1, before.medians[0, fold].num_feature()))
    assert before.medians[0, fold].predict(x) == after.medians[0, fold].predict(x)
    assert after.residuals[7, 0] != before.residuals[7, 0]


def test_trace_inputs_and_scores(compustat):
    detector = TRACE(n_rounds=20, n_jobs=1)
    X = detector.build_inputs(compustat, seed=1)
    assert X.shape == (len(compustat), 2 * len(RAW) + 4)
    assert np.nanmax(np.abs(X[:, -4:])) <= 10
    assert X[:, len(RAW) : 2 * len(RAW)].min() > 0 and X[:, len(RAW) : 2 * len(RAW)].max() < 1.01
    model = detector.fit(X, compustat.labels.astype(int))
    assert np.isfinite(detector.score(model, X)).all()


def test_propagated_attributions_are_complete(compustat):
    pytest.importorskip("numba")
    from ratioboost.detectors.propagation import PropagatedExplainer

    detector = TRACE(n_rounds=20, n_jobs=1)
    X = detector.build_inputs(compustat, seed=0)
    model = detector.fit(X, compustat.labels.astype(int))
    rows = compustat.rows(2003)
    explainer = PropagatedExplainer(detector, model, compustat, 2003, seed=0)
    scores = detector.score(model, X[rows])
    assert explainer.score(4) == pytest.approx(scores[4])
    peers = np.array([10, 50, 90])
    for row in (4, 20):
        fold = explainer.year.folds[row]
        expected = scores[row] - np.mean([explainer.score(p, fold) for p in peers])
        assert explainer.explain(row, peers).sum() == pytest.approx(expected)


def test_tree_shapley_against_enumeration(rng):
    pytest.importorskip("numba")
    import lightgbm as lgb

    from ratioboost.detectors.propagation import FACTORIAL, flatten_trees, tree_shapley, tree_value

    X = rng.normal(size=(600, 5))
    X[rng.random(X.shape) < 0.05] = np.nan
    y = np.nansum(X[:, :2], axis=1) * np.nan_to_num(X[:, 2]) + rng.normal(0, 0.1, 600)
    booster = lgb.train({"verbose": -1, "num_leaves": 12}, lgb.Dataset(X, y), 20)
    trees = flatten_trees([booster])
    x, b = X[0], X[1]
    assert tree_value(trees, x) == pytest.approx(booster.predict(x[None])[0])
    phi = np.zeros(5)
    tree_shapley(trees, x, b, FACTORIAL, phi)

    def worth(subset):
        mixed = b.copy()
        mixed[list(subset)] = x[list(subset)]
        return booster.predict(mixed[None])[0]

    for player in range(5):
        others = [j for j in range(5) if j != player]
        value = sum(
            factorial(size) * factorial(4 - size) / factorial(5) * (worth((*s, player)) - worth(s))
            for size in range(5)
            for s in combinations(others, size)
        )
        assert phi[player] == pytest.approx(value, abs=1e-9)
