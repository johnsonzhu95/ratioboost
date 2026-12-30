"""Run several detectors under one protocol and collect their scores."""

from __future__ import annotations

import json
import logging
import platform
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from .datasets import load_dataset
from .detectors import Detector, make_detector
from .inference import paired_bootstrap
from .metrics import METRICS, evaluate
from .model import rank_average
from .panel import Panel
from .splits import Split, make_splitter

log = logging.getLogger("ratioboost")
BUDGETS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.10)


@dataclass
class Entry:
    """A detector together with the name it carries in result tables."""

    label: str
    detector: Detector
    seeds: int = 5
    settings: str = ""

    @classmethod
    def from_config(cls, config: str | Mapping[str, Any], seeds: int) -> Entry:
        options = {"name": config} if isinstance(config, str) else dict(config)
        detector = make_detector(options["name"], **options.get("params", {}))
        runs = options.get("seeds", seeds) if detector.stochastic else 1
        used = {"name": options["name"], "params": options.get("params", {}), "seeds": runs}
        settings = json.dumps(used, sort_keys=True)
        return cls(options.get("label", options["name"]), detector, runs, settings)


@dataclass
class Results:
    """Labels and scores of all detectors, by period.

    ``members[label][period]`` holds one row of scores per seed; ``scores`` combines them by
    averaging within-period ranks.
    """

    labels: dict[int, np.ndarray]
    rows: dict[int, np.ndarray]
    members: dict[str, dict[int, np.ndarray]] = field(default_factory=dict)
    settings: dict[str, str] = field(default_factory=dict)

    @property
    def periods(self) -> list[int]:
        return list(self.labels)

    def scores(self, label: str) -> dict[int, np.ndarray]:
        return {t: rank_average(s, np.zeros(s.shape[1])) for t, s in self.members[label].items()}

    def by_period(self, budget: float = 0.01) -> pd.DataFrame:
        table = [
            {"detector": name, "period": t, **evaluate(self.labels[t], s, budget)}
            for name in self.members
            for t, s in self.scores(name).items()
        ]
        return pd.DataFrame(table)

    def summary(self, budget: float = 0.01) -> pd.DataFrame:
        """Metrics averaged over the test periods."""
        table = self.by_period(budget).groupby("detector", sort=False)[list(METRICS)]
        return table.mean()

    def budgets(self, budgets: Sequence[float] = BUDGETS) -> pd.DataFrame:
        parts = [self.summary(b).assign(budget=b) for b in budgets]
        return pd.concat(parts).reset_index()

    def seed_variation(self, budget: float = 0.01) -> pd.DataFrame:
        """Mean and standard deviation of single-seed results."""
        table = []
        for name, periods in self.members.items():
            count = len(next(iter(periods.values())))
            runs = [
                {
                    k: np.mean(v)
                    for k, v in pd.DataFrame(
                        [evaluate(self.labels[t], s[i], budget) for t, s in periods.items()]
                    ).items()
                }
                for i in range(count)
            ]
            frame = pd.DataFrame(runs)
            spread = frame.std(ddof=1) if count > 1 else frame.iloc[0] * np.nan
            for metric in METRICS:
                table.append(
                    {
                        "detector": name,
                        "metric": metric,
                        "seeds": count,
                        "mean": frame[metric].mean(),
                        "sd": spread[metric],
                    }
                )
        return pd.DataFrame(table)

    def compare(self, reference: str, n_boot: int = 1000, seed: int = 7) -> pd.DataFrame:
        others = {n: self.scores(n) for n in self.members if n != reference}
        return paired_bootstrap(
            self.labels, self.scores(reference), others, n_boot=n_boot, seed=seed
        )

    def save(self, directory: str | Path) -> None:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        truth = {f"y_{t}": v for t, v in self.labels.items()}
        truth |= {f"rows_{t}": v for t, v in self.rows.items()}
        np.savez_compressed(path / "labels.npz", **truth)
        for name, periods in self.members.items():
            arrays = {str(t): s for t, s in periods.items()}
            info = {"label": name, "settings": self.settings.get(name, "")}
            np.savez_compressed(path / f"scores_{_slug(name)}.npz", **info, **arrays)

    @classmethod
    def load(cls, directory: str | Path) -> Results:
        path = Path(directory)
        with np.load(path / "labels.npz") as truth:
            periods = [int(k[2:]) for k in truth.files if k.startswith("y_")]
            out = cls(
                {t: truth[f"y_{t}"] for t in periods}, {t: truth[f"rows_{t}"] for t in periods}
            )
        for file in sorted(path.glob("scores_*.npz")):
            with np.load(file) as data:
                name = str(data["label"])
                out.members[name] = {t: data[str(t)] for t in periods}
                out.settings[name] = str(data["settings"])
        return out


class Benchmark:
    """All detectors see the same splits, labels, seeds and metrics."""

    def __init__(
        self, panel: Panel, splitter: Any, entries: Sequence[Entry], n_jobs: int = 1
    ) -> None:
        if len({_slug(e.label) for e in entries}) != len(entries):
            raise ValueError("detector labels must differ in more than punctuation")
        self.panel = panel
        self.splits: list[Split] = list(splitter.split(panel))
        self.entries = list(entries)
        self.n_jobs = n_jobs

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any] | str | Path, n_jobs: int | None = None
    ) -> Benchmark:
        settings = read_config(config)
        seeds = settings.get("seeds", 5)
        entries = [Entry.from_config(c, seeds) for c in settings["detectors"]]
        jobs = n_jobs if n_jobs is not None else settings.get("n_jobs", 1)
        return cls(
            load_dataset(settings["dataset"]), make_splitter(settings["split"]), entries, jobs
        )

    def run(self, directory: str | Path | None = None) -> Results:
        """Train and score everything.

        With a directory, results are written after every detector and detectors that are already
        present are skipped, so an interrupted run can be continued.
        """
        labels = {s.period: s.y_test for s in self.splits}
        results = Results(labels, {s.period: s.test for s in self.splits})
        if directory and (Path(directory) / "labels.npz").exists():
            previous = Results.load(directory)
            same = previous.periods == results.periods and all(
                np.array_equal(previous.labels[t], labels[t]) for t in labels
            )
            if not same:
                raise ValueError(f"{directory} contains results of a different protocol")
            results.members, results.settings = previous.members, previous.settings
        for entry in self.entries:
            if entry.label in results.members:
                if results.settings[entry.label] != entry.settings:
                    raise ValueError(
                        f"{directory} contains {entry.label!r} with other settings; "
                        "use a new label or directory"
                    )
                log.info("%s: found, skipped", entry.label)
                continue
            start = time.perf_counter()
            results.members[entry.label] = self._run_entry(entry)
            results.settings[entry.label] = entry.settings
            mean = results.summary().loc[entry.label]
            text = "  ".join(f"{k} {v:.4f}" for k, v in mean.items())
            log.info("%s: %s  (%.0f s)", entry.label, text, time.perf_counter() - start)
            if directory:
                results.save(directory)
        order = [e.label for e in self.entries]
        extra = [n for n in results.members if n not in order]
        results.members = {n: results.members[n] for n in order + extra}
        return results

    def _run_entry(self, entry: Entry) -> dict[int, np.ndarray]:
        detector = entry.detector
        if detector.seeded_inputs:
            runs = [self._run_seeds(detector, [seed])[0] for seed in range(entry.seeds)]
        else:
            runs = self._run_seeds(detector, range(entry.seeds))
        return {s.period: np.stack([run[s.period] for run in runs]) for s in self.splits}

    def _run_seeds(self, detector: Detector, seeds: Sequence[int]) -> list[dict[int, np.ndarray]]:
        inputs = detector.build_inputs(self.panel, seeds[0])
        tasks = [(seed, group) for seed in seeds for group in _shared_training(self.splits)]
        parts = Parallel(self.n_jobs)(
            delayed(_fit_and_score)(detector, inputs, group, seed) for seed, group in tasks
        )
        runs: list[dict[int, np.ndarray]] = [{} for _ in seeds]
        for (seed, _), part in zip(tasks, parts, strict=True):
            runs[seeds.index(seed)] |= part
        return runs


def _shared_training(splits: Sequence[Split]) -> list[list[Split]]:
    """Group consecutive splits that use the same training data."""
    groups: list[list[Split]] = []
    for split in splits:
        if groups and groups[-1][0].train is split.train:
            groups[-1].append(split)
        else:
            groups.append([split])
    return groups


def _fit_and_score(
    detector: Detector, inputs: np.ndarray, splits: list[Split], seed: int
) -> dict[int, np.ndarray]:
    model = detector.fit(inputs[splits[0].train], splits[0].y_train, seed)
    return {s.period: detector.score(model, inputs[s.test]) for s in splits}


def read_config(config: Mapping[str, Any] | str | Path) -> dict[str, Any]:
    if isinstance(config, Mapping):
        return dict(config)
    settings = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    for key in ("dataset", "split", "detectors"):
        if key not in settings:
            raise ValueError(f"{config}: missing section {key!r}")
    return settings


def environment() -> dict[str, str]:
    """Versions that influence the numerical results."""
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in (
        "ratioboost",
        "lightgbm",
        "xgboost",
        "scikit-learn",
        "imbalanced-learn",
        "numpy",
        "pandas",
    ):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out


def write_manifest(directory: str | Path, config: Mapping[str, Any]) -> None:
    content = {"config": config, "environment": environment()}
    text = json.dumps(content, indent=2, default=str)
    (Path(directory) / "manifest.json").write_text(text, encoding="utf-8")


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
