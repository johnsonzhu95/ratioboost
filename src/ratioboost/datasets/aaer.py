"""U.S. accounting misstatements, 1990-2014.

Compustat fundamentals of listed U.S. firms with labels from the Accounting and Auditing
Enforcement Releases of the SEC, published by Bao, Ke, Li, Yu and Zhang (2020), "Detecting
accounting fraud in publicly traded U.S. firms using a machine learning approach", Journal of
Accounting Research 58(1). 146,045 firm-years, 964 of them misstated.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..panel import Panel
from ..schema import PanelSchema, PeerFeature
from ._download import fetch

URL = (
    "https://raw.githubusercontent.com/JarFraud/FraudDetection/master/"
    "data_FraudDetection_JAR2020.csv"
)
SHA256 = "ed4cefd9db2a23d0a13911d9f482fc755d3dcf6c9be0bc051af95ddcae5b286f"

RAW = tuple(
    """
    act ap at ceq che cogs csho dlc dltis dltt dp ib invt ivao ivst lct lt ni ppegt pstk
    re rect sale sstk txp txt xint prcc_f
    """.split()
)
RATIOS = tuple(
    """
    dch_wc ch_rsst dch_rec dch_inv soft_assets ch_cs ch_cm ch_roa issue bm dpi reoa EBIT
    ch_fcf
    """.split()
)
SCHEMA = PanelSchema(
    entity="gvkey",
    time="fyear",
    monetary=tuple(c for c in RAW if c not in ("csho", "prcc_f")),
    counts=("csho",),
    prices=("prcc_f",),
    products={"mv": ("csho", "prcc_f")},
    peers=(
        PeerFeature("size:at", "at"),
        PeerFeature("size:sale", "sale"),
        PeerFeature("size:mv", "mv"),
        PeerFeature("price", "prcc_f"),
        PeerFeature("growth:at", "at", "growth"),
        PeerFeature("growth:sale", "sale", "growth"),
        PeerFeature("growth:csho", "csho", "growth"),
        PeerFeature("growth:mv", "mv", "growth"),
    ),
    groups={
        "Assets": ("act", "at", "che", "invt", "ivao", "ivst", "ppegt", "rect"),
        "Liabilities and equity": (
            "ap",
            "ceq",
            "dlc",
            "dltt",
            "lct",
            "lt",
            "pstk",
            "re",
            "txp",
        ),
        "Income statement": ("cogs", "dp", "ib", "ni", "sale", "txt", "xint"),
        "Financing flows": ("dltis", "sstk"),
        "Market": ("mv", "prcc_f", "csho"),
    },
    label="misstate",
    case="p_aaer",
    ratios=RATIOS,
    raw=RAW,
)


def load(path: str | Path | None = None) -> Panel:
    """Load the panel from a local file or from the cache, downloading it on first use."""
    source = Path(path) if path else fetch(URL, "aaer_jar2020.csv", SHA256)
    frame = pd.read_csv(source).sort_values(["gvkey", "fyear"], ignore_index=True)
    return Panel(frame, SCHEMA)
