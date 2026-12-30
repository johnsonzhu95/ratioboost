import numpy as np
import pandas as pd
import pytest

from ratioboost import Panel, PanelSchema

SCHEMA = PanelSchema(entity="id", time="t", monetary=("a", "b"))


def frame(ids, times):
    n = len(ids)
    return pd.DataFrame({"id": ids, "t": times, "a": np.arange(n) + 1.0, "b": np.ones(n)})


def test_previous_period_needs_consecutive_rows_of_the_same_entity():
    panel = Panel(frame(["x", "y", "x", "x"], [1, 2, 2, 4]), SCHEMA)
    assert panel.previous.tolist() == [-1, -1, 0, -1]
    np.testing.assert_array_equal(panel.lag(panel.item("a")), [np.nan, np.nan, 1.0, np.nan])


def test_row_order_does_not_matter(panel, rng):
    shuffled = rng.permutation(len(panel))
    other = panel.subset(shuffled)
    expected = panel.lag(panel.item("revenue"))[shuffled]
    np.testing.assert_array_equal(other.lag(other.item("revenue")), expected)


def test_duplicates_and_missing_columns_are_reported():
    with pytest.raises(ValueError, match="duplicate"):
        Panel(frame(["x", "x"], [1, 1]), SCHEMA)
    with pytest.raises(KeyError, match="b"):
        Panel(frame(["x"], [1]).drop(columns="b"), SCHEMA)


def test_rescaling_leaves_counts_unchanged(panel):
    scaled = panel.rescaled(1000.0)
    np.testing.assert_array_equal(scaled.item("shares"), panel.item("shares"))
    np.testing.assert_allclose(scaled.item("market_value"), 1000 * panel.item("market_value"))
