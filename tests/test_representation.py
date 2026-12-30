import numpy as np
import pytest

from ratioboost import RatioRepresentation


@pytest.fixture(scope="module")
def fitted(panel):
    return RatioRepresentation().fit(panel)


def columns(representation, view):
    return [i for i, f in enumerate(representation.features_) if f.view == view]


def test_every_pair_appears_once(panel, fitted):
    n = len(panel.schema.ratio_items)
    assert len(fitted.pairs_) == n * (n - 1) // 2
    assert len({frozenset(p) for p in fitted.pairs_}) == len(fitted.pairs_)


def test_denominator_is_the_item_that_is_positive_more_often(panel, fitted):
    positive = {i: (panel.item(i) > 0).mean() for i in panel.schema.ratio_items}
    assert all(positive[a] <= positive[b] for a, b in fitted.pairs_)


def test_level_features_recover_the_ratio(panel, fitted):
    X = fitted.transform(panel)
    a, b = fitted.pairs_[0]
    ratio = np.where(panel.item(b) > 0, panel.item(a) / panel.item(b), np.nan)
    np.testing.assert_allclose(np.sinh(X[:, 0]), ratio, rtol=1e-4)


@pytest.mark.parametrize("factor", [0.5, 2.0, 1000.0])
def test_changing_the_unit_of_all_statements_changes_nothing(panel, fitted, factor):
    before, after = fitted.transform(panel), fitted.transform(panel.rescaled(factor))
    np.testing.assert_allclose(after, before, atol=2e-5)


def test_changing_the_unit_of_one_filer_only_moves_its_peer_ranks(panel, fitted):
    row = panel.rows(8)[0]
    before = fitted.transform(panel)[row]
    after = fitted.transform(panel.rescaled(1000.0, np.array([row])))[row]
    free = columns(fitted, "level") + columns(fitted, "dynamic")
    np.testing.assert_allclose(after[free], before[free], atol=1e-4)
    assert not np.allclose(after[columns(fitted, "peer")], before[columns(fitted, "peer")])


def test_changing_the_unit_of_one_period_keeps_all_views(panel, fitted):
    rows = panel.rows(8)
    before = fitted.transform(panel, rows)
    after = fitted.transform(panel.rescaled(3.0, rows), rows)
    np.testing.assert_allclose(after, before, atol=0.02)
    free = columns(fitted, "level") + columns(fitted, "dynamic")
    np.testing.assert_allclose(after[:, free], before[:, free], atol=1e-4)


def test_subset_of_rows_equals_full_transform(panel, fitted):
    rows = np.array([5, 700, 42])
    np.testing.assert_array_equal(fitted.transform(panel, rows), fitted.transform(panel)[rows])


def test_undefined_ratios_are_missing(panel):
    frame = panel.frame.copy()
    frame.loc[0, "assets"] = 0.0
    changed = type(panel)(frame, panel.schema)
    representation = RatioRepresentation(views=["level"]).fit(changed)
    with_assets = [j for j, (_, b) in enumerate(representation.pairs_) if b == "assets"]
    assert with_assets == [] or np.isnan(representation.transform(changed)[0, with_assets]).all()


def test_anchor_and_raw_options(panel):
    anchored = RatioRepresentation(views=["level"], anchor="assets", include_raw=True).fit(panel)
    n_raw, n_items = len(panel.schema.raw), len(panel.schema.ratio_items)
    assert len(anchored.feature_names) == n_raw + n_items - 1
    assert anchored.transform(panel).shape == (len(panel), n_raw + n_items - 1)


def test_state_round_trip(panel, fitted):
    copy = RatioRepresentation.from_dict(fitted.to_dict())
    np.testing.assert_array_equal(copy.transform(panel), fitted.transform(panel))
