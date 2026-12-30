"""Command line interface."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .audit import rescaling_audit, stability_audit
from .benchmark import Benchmark, Results, read_config, write_manifest
from .datasets import LOADERS, load_dataset
from .detectors import REGISTRY
from .model import RatioBoost
from .splits import make_splitter


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        args.run(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ratioboost", description="Scale-free detection of rare events in financial panels."
    )
    commands = parser.add_subparsers(required=True, metavar="command")

    p = commands.add_parser("run", help="run a benchmark configuration")
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, required=True, help="directory for scores and tables")
    p.add_argument("--jobs", type=int, help="parallel trainings (default: value in the config)")
    p.set_defaults(run=_run)

    p = commands.add_parser("compare", help="bootstrap comparison with a reference detector")
    p.add_argument("results", type=Path)
    p.add_argument("--reference", default="RatioBoost")
    p.add_argument("--draws", type=int, default=1000)
    p.set_defaults(run=_compare)

    p = commands.add_parser("audit", help="unit-change or stability audit of the detectors")
    p.add_argument("kind", choices=("rescaling", "stability"))
    p.add_argument("config", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--only", nargs="*", help="labels of the detectors to audit")
    p.set_defaults(run=_audit)

    p = commands.add_parser("explain", help="write review notes for the shortlist of one period")
    p.add_argument("config", type=Path)
    p.add_argument("--period", type=int, required=True)
    p.add_argument("--budget", type=float, default=0.01, help="inspected share (default 0.01)")
    p.add_argument("--top", type=int, default=5, help="number of notes")
    p.add_argument("--out", type=Path, required=True, help="Markdown file")
    p.set_defaults(run=_explain)

    p = commands.add_parser("list", help="show available datasets and detectors")
    p.set_defaults(run=_list)
    return parser


def _run(args: argparse.Namespace) -> None:
    benchmark = Benchmark.from_config(args.config, args.jobs)
    args.out.mkdir(parents=True, exist_ok=True)
    results = benchmark.run(args.out)
    write_manifest(args.out, read_config(args.config))
    _write(results.summary().reset_index(), args.out / "summary.csv")
    _write(results.by_period(), args.out / "by_period.csv")
    _write(results.budgets(), args.out / "budgets.csv")
    _write(results.seed_variation(), args.out / "seed_variation.csv")
    print(results.summary().round(4).to_string())


def _compare(args: argparse.Namespace) -> None:
    results = Results.load(args.results)
    if args.reference not in results.members:
        raise ValueError(f"{args.reference!r} is not one of {sorted(results.members)}")
    table = results.compare(args.reference, n_boot=args.draws)
    _write(table, args.results / "comparison.csv")
    print(table.round(4).to_string(index=False))


def _audit(args: argparse.Namespace) -> None:
    benchmark = Benchmark.from_config(args.config)
    chosen = [e for e in benchmark.entries if not args.only or e.label in args.only]
    if not chosen:
        raise ValueError(f"no such detector; labels: {[e.label for e in benchmark.entries]}")
    log = logging.getLogger("ratioboost")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    parts = []
    for entry in chosen:
        if args.kind == "rescaling":
            tables = [
                rescaling_audit(entry.detector, benchmark.panel, split)
                for split in benchmark.splits
            ]
            table = pd.concat(tables)
        else:
            importance = {}
            inputs = entry.detector.build_inputs(benchmark.panel, 0)
            for split in benchmark.splits:
                seeds = range(entry.seeds)
                models = [entry.detector.fit(inputs[split.train], split.y_train, s) for s in seeds]
                importance[split.period] = entry.detector.global_importance(
                    models, benchmark.panel, split.train, split.test
                )
            frame = pd.DataFrame(importance).T
            table = stability_audit(frame).assign(units=frame.shape[1])
        table.insert(0, "detector", entry.label)
        parts.append(table)
        _write(pd.concat(parts), args.out)
        log.info("%s: done", entry.label)
    table = pd.concat(parts, ignore_index=True)
    keys = ["detector", "factor"] if args.kind == "rescaling" else ["detector"]
    drop = [c for c in ("period", "from", "to") if c in table]
    print(table.drop(columns=drop).groupby(keys, sort=False).mean().round(4).to_string())


def _explain(args: argparse.Namespace) -> None:
    settings = read_config(args.config)
    panel = load_dataset(settings["dataset"])
    split_config = {**settings["split"], "periods": [args.period]}
    split = next(make_splitter(split_config).split(panel))
    model = RatioBoost(n_ensembles=settings.get("seeds", 5)).fit(panel, split.train, split.y_train)
    rows = model.shortlist(panel, args.period, args.budget)[: args.top]
    explanation = model.explain(panel, panel.rows(args.period))
    entity = panel.frame[panel.schema.entity]
    notes = [
        explanation.memo(row, f"{rank}. {panel.schema.entity} {entity[row]}, {args.period}")
        for rank, row in enumerate(rows, 1)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(notes), encoding="utf-8")
    print(f"wrote {len(notes)} notes to {args.out}")


def _list(args: argparse.Namespace) -> None:
    print("datasets: ", ", ".join(sorted(LOADERS)))
    print("detectors:", ", ".join(sorted(REGISTRY)))


def _write(table: pd.DataFrame, path: Path) -> None:
    table.to_csv(path, index=False, float_format="%.6g")


if __name__ == "__main__":
    sys.exit(main())
