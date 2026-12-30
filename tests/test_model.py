import numpy as np
import pytest

from ratioboost import RatioBoost
from ratioboost.audit import deletion_audit, stability_audit
from ratioboost.explain import attribution_map
from ratioboost.metrics import auc


@pytest.fixture(scope="module")
def model(panel, split):
    return RatioBoost(n_ensembles=2, n_rounds=60).fit(panel, split.train, split.y_train)


def test_finds_the_planted_signal(model, panel, split):
    assert auc(split.y_test, model.score(panel, split.test)) > 0.8


def test_scores_do_not_depend_on_the_unit(model, panel, split):
    expected = model.score(panel, split.test)
    np.testing.assert_allclose(model.score(panel.rescaled(1000.0), split.test), expected, atol=0.02)


def test_training_is_reproducible(model, panel, split):
    again = RatioBoost(n_ensembles=2, n_rounds=60, n_jobs=2).fit(panel, split.train, split.y_train)
    np.testing.assert_array_equal(
        again.member_scores(panel, split.test), model.member_scores(panel, split.test)
    )


def test_save_and_load(model, panel, split, tmp_path):
    model.save(tmp_path / "model")
    loaded = RatioBoost.load(tmp_path / "model")
    np.testing.assert_array_equal(loaded.score(panel, split.test), model.score(panel, split.test))


def test_shortlist_has_the_size_of_the_budget(model, panel):
    rows = model.shortlist(panel, 12, budget=0.05)
    assert len(rows) == round(0.05 * len(panel.rows(12)))
    scores = model.score(panel, panel.rows(12))
    assert set(scores[np.searchsorted(panel.rows(12), rows)]) >= {scores.max()}


def test_attributions_are_conserved_at_every_level(model, panel, split):
    explanation = model.explain(panel, split.test, members=[0])
    raw = model.boosters_[0].predict(explanation.inputs, raw_score=True)
    np.testing.assert_allclose(explanation.output, raw, atol=1e-6)
    total = explanation.contributions.sum(axis=1)
    for level in ("item", "group", "view"):
        np.testing.assert_allclose(explanation.at(level).sum(axis=1), total, atol=1e-9)


def test_attribution_map_is_row_stochastic_and_symmetric(model):
    features = model.representation.features_
    mapping = attribution_map(features, model.representation.schema_.items)
    np.testing.assert_allclose(mapping.sum(axis=1), 1.0)
    pairs = [i for i, f in enumerate(features) if len(f.items) == 2]
    assert set(np.unique(mapping[pairs])) == {0.0, 0.5}


def test_reasons_and_memo(model, panel, split):
    explanation = model.explain(panel, split.test)
    row = split.test[3]
    reasons = explanation.reasons(row, top=4)
    assert reasons["contribution"].abs().is_monotonic_decreasing
    level = reasons[reasons["view"] == "level"]
    for r in level.itertuples():
        a, b = r.feature.split("/")
        assert r.value == pytest.approx(panel.item(a)[row] / panel.item(b)[row], rel=1e-3)
    assert "| Relation | Value |" in explanation.memo(row)
    with pytest.raises(KeyError):
        explanation.reasons(-5)


def test_masking_important_features_hurts_more(model, panel, split):
    table = deletion_audit(model, panel, split.test, split.y_test, counts=(0, 15))
    assert table["auc_ranked"].iloc[1] < table["auc_random"].iloc[1]


def test_stability_audit(model, panel, split):
    importance = model.explain(panel, split.test).importance().to_frame("a").T
    table = stability_audit(importance.loc[["a", "a"]], top=3)
    assert table["spearman"].iloc[0] == pytest.approx(1.0)
    assert table["top_overlap"].iloc[0] == 1.0


def test_input_checks(panel, split):
    with pytest.raises(ValueError, match="both classes"):
        RatioBoost().fit(panel, split.train, np.zeros(len(split.train)))
    with pytest.raises(ValueError, match="same length"):
        RatioBoost().fit(panel, split.train, split.y_train[:-1])
    with pytest.raises(RuntimeError, match="fit"):
        RatioBoost().score(panel)
