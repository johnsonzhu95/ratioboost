"""Bankruptcy of U.S. listed companies, 2001-2018.

Three-year windows of 18 accounting items in millions of dollars, published by Lombardo,
Pellegrino, Adosoglou, Cagnoni, Pardalos and Poggi (2022), "Machine learning for bankruptcy
prediction in the American stock market: dataset and benchmarks", Future Internet 14(8):244, under
CC BY 4.0. Each of the 6,190 companies contributes one labelled year and the two years before it;
the earlier years are unlabelled context rows.

The archive ``dataset_paper.zip`` is used. The flat CSV of the same repository lost the decimal
points of some values and must not be used for ratios.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..panel import Panel
from ..schema import PanelSchema, PeerFeature
from ._download import fetch

URL = "https://raw.githubusercontent.com/sowide/bankruptcy_dataset/main/dataset_paper.zip"
SHA256 = "86d6ec8c34f1cb17e4acb5429fc02ca62988abfb621149a4ce0c4122a4f6983c"

ITEMS = tuple(
    """
    current_assets total_assets cost_of_goods_sold total_long_term_debt
    depreciation_and_amortization ebit ebitda gross_profit inventory
    total_current_liabilities net_income retained_earnings total_receivables
    total_revenue market_value total_liabilities total_operating_expenses
    """.split()
)
RATIOS = ("wc_ta", "re_ta", "ebit_ta", "mv_tl", "sales_ta")
SCHEMA = PanelSchema(
    entity="cik",
    time="fyear",
    monetary=ITEMS,
    peers=(
        PeerFeature("size:total_assets", "total_assets"),
        PeerFeature("size:total_revenue", "total_revenue"),
        PeerFeature("size:market_value", "market_value"),
        PeerFeature("growth:total_assets", "total_assets", "growth"),
        PeerFeature("growth:total_revenue", "total_revenue", "growth"),
        PeerFeature("growth:market_value", "market_value", "growth"),
    ),
    groups={
        "Assets": ("current_assets", "inventory", "total_assets", "total_receivables"),
        "Liabilities and equity": (
            "retained_earnings",
            "total_current_liabilities",
            "total_liabilities",
            "total_long_term_debt",
        ),
        "Income statement": (
            "cost_of_goods_sold",
            "depreciation_and_amortization",
            "ebit",
            "ebitda",
            "gross_profit",
            "net_income",
            "total_operating_expenses",
            "total_revenue",
        ),
        "Market": ("market_value",),
    },
    label="failed",
    ratios=RATIOS,
)


def load(path: str | Path | None = None) -> Panel:
    """Load the panel from a local copy of the archive or from the cache."""
    source = Path(path) if path else fetch(URL, "bankruptcy_paper.zip", SHA256)
    parts = []
    with zipfile.ZipFile(source) as archive:
        for part in ("train", "validation", "test"):
            with archive.open(f"dataset_paper/financial_{part}.csv") as file:
                parts.append(pd.read_csv(file))
    wide = pd.concat(parts, ignore_index=True)
    return Panel(add_altman_ratios(_to_long(wide)), SCHEMA)


def _to_long(wide: pd.DataFrame) -> pd.DataFrame:
    """One row per company and year. Prefix 3 marks the labelled year, 1 the earliest."""
    blocks = []
    for prefix in (1, 2, 3):
        block = wide[[f"{prefix}_{item}" for item in ITEMS]].set_axis(list(ITEMS), axis=1)
        block.insert(0, "cik", wide["cik"])
        block.insert(1, "fyear", wide["fyear"] - (3 - prefix))
        label = (wide["status_label"] == "failed").astype(float) if prefix == 3 else np.nan
        blocks.append(block.assign(failed=label))
    return pd.concat(blocks).sort_values(["cik", "fyear"], ignore_index=True)


def add_altman_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    """The five variables of Altman's Z-score."""
    assets = frame["total_assets"].where(frame["total_assets"] > 0)
    liabilities = frame["total_liabilities"].where(frame["total_liabilities"] > 0)
    working_capital = frame["current_assets"] - frame["total_current_liabilities"]
    return frame.assign(
        wc_ta=working_capital / assets,
        re_ta=frame["retained_earnings"] / assets,
        ebit_ta=frame["ebit"] / assets,
        mv_tl=frame["market_value"] / liabilities,
        sales_ta=frame["total_revenue"] / assets,
    )
