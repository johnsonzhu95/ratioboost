"""Checks on the public datasets. Set RATIOBOOST_DATA to a cache directory to run them."""

import os

import numpy as np
import pytest

from ratioboost import RollingOrigin, load_dataset, make_detector
from ratioboost.metrics import evaluate

pytestmark = pytest.mark.download


def test_misstatement_panel_and_protocol(aaer):
    assert len(aaer) == 146_045
    assert int(aaer.labels.sum()) == 964
    splits = {s.period: s for s in RollingOrigin([2003, 2008], 1991).split(aaer)}
    assert (len(splits[2003].train), int(splits[2003].y_train.sum())) == (67_166, 402)
    assert (len(splits[2008].test), int(splits[2008].y_test.sum())) == (5_612, 26)


def test_reference_result(aaer):
    split = next(RollingOrigin([2003], 1991).split(aaer))
    detector = make_detector("lightgbm")
    X = detector.build_inputs(aaer)
    scores = detector.score(detector.fit(X[split.train], split.y_train), X[split.test])
    assert evaluate(split.y_test, scores)["auc"] == pytest.approx(0.728, abs=0.01)


@pytest.mark.skipif("RATIOBOOST_DATA" not in os.environ, reason="RATIOBOOST_DATA is not set")
def test_bankruptcy_panel():
    panel = load_dataset("bankruptcy")
    labelled = ~np.isnan(panel.labels)
    assert labelled.sum() == 6_190
    assert int(np.nansum(panel.labels)) == 502
    assert (panel.previous[labelled] >= 0).all()
