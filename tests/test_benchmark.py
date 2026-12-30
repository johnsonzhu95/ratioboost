import numpy as np
import pandas as pd
import pytest
import yaml

from ratioboost import Benchmark, Detector, Entry, Results, RollingOrigin, make_detector, register
from ratioboost.audit import rescaling_audit
from ratioboost.cli import main
from ratioboost.detectors import REGISTRY

CONFIG = {
    "dataset": {"name": "synthetic", "n_firms": 150, "n_quarters": 12},
    "split": {"kind": "rolling", "periods": [10, 11], "train_start": 1, "gap": 2},
    "seeds": 2,
    "detectors": [
        {"name": "ratioboost", "label": "RatioBoost", "params": {"n_rounds": 30}},
        {"name": "lightgbm", "label": "LightGBM", "params": {"n_rounds": 30}},
        {"name": "logit", "label": "Logit", "params": {"inputs": "ratios"}},
    ],
}


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "name",
    [
        "additive_stumps",
        "balanced_logit",
        "logit",
        "neural_network",
        "random_forest",
        "rusboost",
        "xgboost",
    ],
)
def test_standard_detectors(name, panel, split):
    pytest.importorskip({"rusboost": "imblearn", "xgboost": "xgboost"}.get(name, "sklearn"))
    params = {"max_iter": 5} if name == "neural_network" else {}
    detector = make_detector(name, inputs="raw+ratios", **params)
    X = detector.build_inputs(panel)
    scores = detector.score(detector.fit(X[split.train], split.y_train), X[split.test])
    assert scores.shape == split.test.shape
    assert np.isfinite(scores).all()


def test_results_can_be_saved_resumed_and_reloaded(tmp_path):
    first = Benchmark.from_config(CONFIG).run(tmp_path)
    marker = (tmp_path / "scores_logit.npz").stat().st_mtime_ns
    second = Benchmark.from_config(CONFIG).run(tmp_path)
    assert (tmp_path / "scores_logit.npz").stat().st_mtime_ns == marker
    pd.testing.assert_frame_equal(first.summary(), second.summary())
    loaded = Results.load(tmp_path)
    pd.testing.assert_frame_equal(loaded.summary().sort_index(), first.summary().sort_index())
    assert first.members["RatioBoost"][10].shape[0] == 2
    assert first.members["Logit"][10].shape[0] == 1


def test_changed_settings_are_not_silently_reused(tmp_path):
    Benchmark.from_config(CONFIG).run(tmp_path)
    changed = {**CONFIG, "detectors": [{**CONFIG["detectors"][0], "params": {"n_rounds": 10}}]}
    with pytest.raises(ValueError, match="other settings"):
        Benchmark.from_config(changed).run(tmp_path)
    other_split = {**CONFIG, "split": {**CONFIG["split"], "periods": [9]}}
    with pytest.raises(ValueError, match="different protocol"):
        Benchmark.from_config(other_split).run(tmp_path)


def test_labels_must_map_to_different_files():
    twins = [{"name": "logit", "label": label} for label in ("Logit (raw)", "Logit raw")]
    with pytest.raises(ValueError, match="punctuation"):
        Benchmark.from_config({**CONFIG, "detectors": twins})


def test_parallel_runs_give_identical_scores():
    serial = Benchmark.from_config(CONFIG, n_jobs=1).run()
    parallel = Benchmark.from_config(CONFIG, n_jobs=2).run()
    np.testing.assert_array_equal(
        serial.members["RatioBoost"][11], parallel.members["RatioBoost"][11]
    )


def test_custom_detector(panel):
    class Leverage(Detector):
        stochastic = False

        def build_inputs(self, panel, seed=0, refit=True):
            return panel.matrix(["leverage"])

        def fit(self, X, y, seed=0):
            return None

        def score(self, model, X):
            return X[:, 0]

    register("leverage", Leverage)
    try:
        benchmark = Benchmark(
            panel, RollingOrigin([12], 1), [Entry.from_config("leverage", seeds=3)]
        )
        assert benchmark.run().members["leverage"][12].shape[0] == 1
        with pytest.raises(ValueError, match="already registered"):
            register("leverage", Leverage)
    finally:
        REGISTRY.pop("leverage")


def test_rescaling_audit_separates_scale_free_and_raw_detectors(panel, split):
    free = rescaling_audit(make_detector("ratioboost", n_rounds=40), panel, split, [1000.0])
    raw = rescaling_audit(make_detector("lightgbm", n_rounds=40), panel, split, [1000.0])
    assert free["rank_correlation"].iloc[0] > 0.999
    assert raw["rank_correlation"].iloc[0] < 0.95


def test_command_line(config, tmp_path, capsys):
    out = tmp_path / "run"
    assert main(["run", str(config), "--out", str(out)]) == 0
    assert {"summary.csv", "by_period.csv", "budgets.csv", "manifest.json"} <= {
        p.name for p in out.iterdir()
    }
    assert main(["compare", str(out), "--draws", "20"]) == 0
    audit = [
        "audit",
        "rescaling",
        str(config),
        "--only",
        "LightGBM",
        "--out",
        str(tmp_path / "a.csv"),
    ]
    assert main(audit) == 0
    audit[1], audit[-1] = "stability", str(tmp_path / "s.csv")
    assert main(audit) == 0
    notes = tmp_path / "notes.md"
    assert main(["explain", str(config), "--period", "11", "--top", "2", "--out", str(notes)]) == 0
    assert notes.read_text(encoding="utf-8").count("### ") <= 2
    assert main(["list"]) == 0
    capsys.readouterr()
    assert main(["run", str(tmp_path / "missing.yaml"), "--out", str(out)]) == 1
    assert "error:" in capsys.readouterr().err


def test_unknown_names_are_reported():
    with pytest.raises(ValueError, match="unknown detector"):
        make_detector("nope")
    with pytest.raises(ValueError, match="unknown dataset"):
        Benchmark.from_config({**CONFIG, "dataset": "nope"})
