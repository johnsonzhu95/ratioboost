"""Describe your own panel with a schema.

A made-up set of bank call reports with quarterly data: item names, sections and the event
definition differ from the built-in datasets, the workflow stays the same.
"""

import numpy as np
import pandas as pd

from ratioboost import (
    Benchmark,
    Entry,
    Panel,
    PanelSchema,
    RatioBoost,
    RollingOrigin,
    make_detector,
    size_and_growth,
)

SCHEMA = PanelSchema(
    entity="bank_id",
    time="quarter",
    monetary=("total_assets", "loans", "provisions", "deposits", "equity", "interest_income"),
    peers=size_and_growth(size=["total_assets"], growth=["loans", "deposits"]),
    groups={
        "Asset side": ("total_assets", "loans", "provisions"),
        "Funding": ("deposits", "equity"),
        "Income": ("interest_income",),
    },
    label="distress_next_year",
)


def simulate(n_banks: int = 500, n_quarters: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_banks * n_quarters
    weakness = np.repeat(rng.normal(size=n_banks), n_quarters) + rng.normal(0, 0.5, n)
    assets = np.exp(np.repeat(rng.normal(7, 1.5, n_banks), n_quarters) + rng.normal(0, 0.05, n))
    loans = assets * rng.uniform(0.5, 0.8, n)
    return pd.DataFrame(
        {
            "bank_id": np.repeat(np.arange(n_banks), n_quarters),
            "quarter": np.tile(np.arange(n_quarters), n_banks),
            "total_assets": assets,
            "loans": loans,
            "provisions": loans * 0.01 * np.exp(0.8 * weakness),
            "deposits": assets * rng.uniform(0.6, 0.85, n),
            "equity": assets * (0.10 - 0.02 * weakness),
            "interest_income": loans * rng.uniform(0.008, 0.012, n),
            "distress_next_year": (weakness + rng.normal(0, 0.8, n) > 2.4).astype(int),
        }
    )


def main() -> None:
    panel = Panel(simulate(), SCHEMA)
    protocol = RollingOrigin(periods=[17, 18, 19], train_start=1, gap=4)
    benchmark = Benchmark(
        panel,
        protocol,
        [
            Entry("RatioBoost", make_detector("ratioboost"), seeds=3),
            Entry("LightGBM (raw)", make_detector("lightgbm"), seeds=3),
        ],
    )
    print(benchmark.run().summary(budget=0.05).round(3))

    split = benchmark.splits[-1]
    model = RatioBoost(n_ensembles=3).fit(panel, split.train, split.y_train)
    print("\n", model.explain(panel, split.test).importance("group").round(3), sep="")


if __name__ == "__main__":
    main()
