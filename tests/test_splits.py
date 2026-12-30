import numpy as np
import pytest

from ratioboost import RollingOrigin, TrainOnce


def test_training_data_ends_before_the_gap(panel):
    for split in RollingOrigin([9, 12], train_start=2, gap=3).split(panel):
        assert panel.time[split.train].min() == 2
        assert panel.time[split.train].max() == split.period - 3
        assert set(panel.time[split.test]) == {split.period}


def test_running_cases_are_hidden_from_training(panel):
    # Events last three quarters, so a gap of one leaves events that reach into the test period.
    options = {"periods": [10], "train_start": 0, "gap": 1}
    kept = next(RollingOrigin(**options, case_policy="keep").split(panel))
    relabelled = next(RollingOrigin(**options).split(panel))
    dropped = next(RollingOrigin(**options, case_policy="drop").split(panel))
    running = set(panel.cases[kept.test[kept.y_test == 1]])
    affected = np.isin(panel.cases[kept.train], list(running))
    assert affected.any()
    assert relabelled.y_train[affected].sum() == 0
    assert relabelled.y_train.sum() == kept.y_train.sum() - affected.sum()
    assert len(dropped.train) == len(kept.train) - affected.sum()
    assert relabelled.y_test.sum() == kept.y_test.sum()


def test_sliding_window(panel):
    split = next(RollingOrigin([12], train_start=0, gap=2, window=4).split(panel))
    assert sorted(set(panel.time[split.train])) == [7, 8, 9, 10]


def test_train_once_shares_the_training_rows(panel):
    splits = list(TrainOnce([10, 12], train_start=1, train_end=8).split(panel))
    assert splits[0].train is splits[1].train


def test_unlabelled_rows_are_context_only(panel):
    frame = panel.frame.copy()
    frame["event"] = frame["event"].where(frame["quarter"] != 6)
    partial = type(panel)(frame, panel.schema)
    split = next(RollingOrigin([12], train_start=1).split(partial))
    assert 6 not in set(partial.time[split.train])


def test_test_periods_must_follow_training():
    with pytest.raises(ValueError):
        TrainOnce([8], train_start=1, train_end=8)
