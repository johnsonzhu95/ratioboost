"""Simulated quarterly panel for tests and for trying the API without a download.

The numbers have no empirical meaning. Events inflate receivables and revenue while operating cash
flow stays behind, so the signal sits in relations between items and not in their size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..panel import Panel
from ..schema import PanelSchema, size_and_growth

SCHEMA = PanelSchema(
    entity="firm",
    time="quarter",
    monetary=("assets", "receivables", "inventory", "debt", "revenue", "costs", "cash_flow"),
    counts=("shares",),
    prices=("price",),
    products={"market_value": ("shares", "price")},
    peers=size_and_growth(size=("assets", "market_value"), growth=("revenue", "shares")),
    groups={
        "Balance sheet": ("assets", "receivables", "inventory", "debt"),
        "Performance": ("revenue", "costs", "cash_flow"),
        "Market": ("market_value", "price", "shares"),
    },
    label="event",
    case="event_id",
    ratios=("receivable_days", "leverage"),
)


def load(
    n_firms: int = 400, n_quarters: int = 16, event_rate: float = 0.04, seed: int = 0
) -> Panel:
    rng = np.random.default_rng(seed)
    shape = (n_firms, n_quarters)

    def share(level: float, spread: float = 0.35, drift: float = 0.08) -> np.ndarray:
        firm = rng.normal(np.log(level), spread, (n_firms, 1))
        return np.exp(firm + rng.normal(0, drift, shape))

    growth = rng.normal(0.02, 0.05, shape).cumsum(axis=1)
    assets = np.exp(rng.normal(5, 1.8, (n_firms, 1)) + growth)
    event = np.zeros(shape, dtype=int)
    event_id = np.full(shape, np.nan)
    starts = rng.random(shape) < event_rate / 3
    for number, (i, t) in enumerate(np.argwhere(starts)):
        event[i, t : t + 3] = 1
        event_id[i, t : t + 3] = number
    revenue = assets * share(0.3) * (1 + 0.15 * event)
    costs = revenue * share(0.7, 0.1, 0.03)
    price = np.exp(rng.normal(3, 0.6, (n_firms, 1)) + rng.normal(0, 0.12, shape))
    data = {
        "assets": assets,
        "receivables": revenue * share(0.5) * (1 + 0.6 * event),
        "inventory": costs * share(0.4),
        "debt": assets * share(0.35),
        "revenue": revenue,
        "costs": costs,
        "cash_flow": (revenue - costs) * (1 - 0.8 * event) + assets * rng.normal(0, 0.02, shape),
        "shares": assets * share(0.05),
        "price": price,
        "event": event,
        "event_id": event_id,
    }
    frame = pd.DataFrame({k: v.ravel() for k, v in data.items()})
    frame.insert(0, "firm", np.repeat(np.arange(n_firms), n_quarters))
    frame.insert(1, "quarter", np.tile(np.arange(n_quarters), n_firms))
    frame["receivable_days"] = 90 * frame["receivables"] / frame["revenue"]
    frame["leverage"] = frame["debt"] / frame["assets"]
    return Panel(frame, SCHEMA)
